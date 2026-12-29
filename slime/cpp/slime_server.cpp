// Slime TCP offload server. SLT1 + u32 op + u32 size + payload in;
// u32 size + payload out (UTF-8 health or binary SLR1/PHR1). All integers LE.
#include "slime_capi.h"
#include "slime_proto.h"
#include "slime_wire.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
static_assert(std::endian::native == std::endian::little, "slime_wire.hpp requires LE");
using Clock = std::chrono::steady_clock;

constexpr uint32_t max_frame = SLIME_MAX_FRAME_BYTES;
constexpr size_t kShrinkThreshold = 1024u * 1024u;
constexpr unsigned max_clients = 32;
constexpr int kMaxCpuSolves = 2;
constexpr int kMaxCudaSolves = 1;
constexpr int kIdleTimeoutMs = 300 * 1000;
constexpr int kHeaderDeadlineSec = 30;
constexpr int kPayloadDeadlineSec = 60;

std::atomic<unsigned> clients{0};
volatile sig_atomic_t g_stop = 0;
int g_has_cuda = 0;

int max_omp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

class Semaphore {
public:
    explicit Semaphore(int count) : count_(count) {}
    bool acquire() {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [&] { return count_ > 0 || g_stop; });
        if (g_stop && count_ <= 0) return false;
        --count_;
        return true;
    }
    void release() {
        {
            std::lock_guard lock(mu_);
            ++count_;
        }
        cv_.notify_one();
    }
    void wake_all() { cv_.notify_all(); }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    int count_;
};

struct SemaphoreGuard {
    Semaphore* sem = nullptr;
    explicit SemaphoreGuard(Semaphore& s) : sem(s.acquire() ? &s : nullptr) {}
    explicit operator bool() const { return sem != nullptr; }
    ~SemaphoreGuard() { if (sem) sem->release(); }
    SemaphoreGuard(const SemaphoreGuard&) = delete;
    SemaphoreGuard& operator=(const SemaphoreGuard&) = delete;
};

Semaphore cpu_slots{kMaxCpuSolves};
Semaphore cuda_slots{kMaxCudaSolves};

void on_signal(int) {
    g_stop = 1;
}

void install_signal_handlers() {
    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
}

int remaining_ms(Clock::time_point deadline) {
    const auto now = Clock::now();
    if (now >= deadline) return 0;
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    return static_cast<int>(std::clamp<int64_t>(ms, 0, kIdleTimeoutMs));
}

bool wait_readable(int fd, int timeout_ms) {
    const auto end = Clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
    for (;;) {
        if (g_stop) return false;
        const int slice = std::min(1000, remaining_ms(end));
        if (slice <= 0) return false;
        pollfd pfd{fd, POLLIN, 0};
        const int rc = poll(&pfd, 1, slice);
        if (rc < 0 && errno == EINTR) continue;
        if (rc > 0) return (pfd.revents & (POLLIN | POLLERR | POLLHUP)) != 0;
        if (rc < 0) return false;
    }
}

bool read_header(int fd, uint8_t* dst, size_t len) {
    // Allow long idle keep-alive before the first byte; once a frame starts, enforce a tight deadline.
    if (!wait_readable(fd, kIdleTimeoutMs)) return false;
    const auto deadline = Clock::now() + std::chrono::seconds(kHeaderDeadlineSec);
    while (len) {
        const int wait = remaining_ms(deadline);
        if (wait == 0 || !wait_readable(fd, wait)) return false;
        const ssize_t n = recv(fd, dst, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        dst += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool read_payload(int fd, uint8_t* dst, size_t len) {
    const auto deadline = Clock::now() + std::chrono::seconds(kPayloadDeadlineSec);
    while (len) {
        const int wait = remaining_ms(deadline);
        if (wait == 0 || !wait_readable(fd, wait)) return false;
        const ssize_t n = recv(fd, dst, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        dst += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool write_all(int fd, const uint8_t* src, size_t len, int flags = 0) {
    while (len) {
        const ssize_t n = send(fd, src, len, flags | MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        src += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool reply(int fd, const uint8_t* bytes, size_t size) {
    if (!size || size > max_frame) return false;
    const auto len = static_cast<uint32_t>(size);
    return write_all(fd, reinterpret_cast<const uint8_t*>(&len), sizeof len, MSG_MORE)
        && write_all(fd, bytes, size);
}

void serve(int fd) {
    const int on = 1;
    const timeval idle{300, 0};
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on) ||
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &idle, sizeof idle) ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &idle, sizeof idle)) return;

    uint8_t header[12];
    std::vector<uint8_t> request;
    while (!g_stop && read_header(fd, header, sizeof header)) {
        if (std::memcmp(header, SLIME_MAGIC_SLT1, 4)) {
            std::fprintf(stderr, "slime_server: bad SLT1 magic\n");
            return;
        }
        slime::wire::Reader r{header, sizeof header, 4};
        const auto op = r.u32();
        const auto size = r.u32();
        if (op == 0 && size == 0) {
            const auto health = std::string("OK:") + slime_version_string() + ":"
                              + std::to_string(max_omp_threads())
                              + ":cuda=" + std::to_string(g_has_cuda);
            if (!reply(fd, reinterpret_cast<const uint8_t*>(health.data()), health.size())) return;
            continue;
        }
        if ((op != 1 && op != 2) || size > max_frame) {
            std::fprintf(stderr, "slime_server: rejected op=%u size=%u\n", op, size);
            return;
        }
        request.resize(size);
        if (size > 0 && !read_payload(fd, request.data(), size)) return;
        uint8_t* out = nullptr;
        size_t len = 0;
        int rc = 0;
        // Nonzero status may still carry an encoded diagnostic. Forward it too.
        if (op == 1) {
            SemaphoreGuard slot(cpu_slots);
            if (!slot) return;
            rc = slime_solve_binary(request.data(), size, &out, &len);
        } else {
            SemaphoreGuard slot(cuda_slots);
            if (!slot) return;
            rc = slime_physarum_solve_binary(request.data(), size, &out, &len);
        }
        if (request.capacity() > kShrinkThreshold) {
            std::vector<uint8_t>().swap(request);
        }
        std::unique_ptr<uint8_t, decltype(&slime_free_buffer)> owned(out, slime_free_buffer);
        if (!out) {
            std::fprintf(stderr, "slime_server: op=%u returned null buffer (rc=%d)\n", op, rc);
            return;
        }
        if (!reply(fd, out, len)) return;
    }
}

void session(int fd) noexcept {
    try {
        serve(fd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Slime connection error: %s\n", e.what());
    }
    close(fd);
    --clients;
}

int bind_listener(const char* host, const char* port_str) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo* list = nullptr;
    const int gai = getaddrinfo(host, port_str, &hints, &list);
    if (gai != 0) {
        std::fprintf(stderr, "slime_server: getaddrinfo(%s, %s): %s\n",
                     host, port_str, gai_strerror(gai));
        return -1;
    }
    int bound_fd = -1;
    for (addrinfo* ai = list; ai; ai = ai->ai_next) {
        const int fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        const int on = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on);
        if (bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && listen(fd, max_clients) == 0) {
            bound_fd = fd;
            break;
        }
        close(fd);
    }
    freeaddrinfo(list);
    if (bound_fd < 0) std::perror("slime_server: listen");
    return bound_fd;
}
} // namespace

int main(int argc, char** argv) {
    const char* host = argc > 1 ? argv[1] : "127.0.0.1";
    const std::string_view arg = argc > 2 ? argv[2] : "8741";
    uint16_t port = 0;
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), port);
    if (argc > 3 || parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size() || !port) {
        std::fprintf(stderr, "usage: %s [bind_host [port]]\n", argv[0]);
        return 2;
    }
    install_signal_handlers();
    const std::string port_str(arg);
    const int fd = bind_listener(host, port_str.c_str());
    if (fd < 0) return 1;
    g_has_cuda = slime_has_cuda();
    std::fprintf(stderr, "%s listening on %s:%u (cuda=%d, cpu_slots=%d, cuda_slots=%d)\n",
                 slime_version_string(), host, unsigned(port), g_has_cuda, kMaxCpuSolves, kMaxCudaSolves);
    while (!g_stop) {
        pollfd pfd{fd, POLLIN, 0};
        const int rc = poll(&pfd, 1, 250);
        if (rc < 0) {
            if (errno == EINTR) continue;
            std::perror("slime_server: poll");
            break;
        }
        if (rc == 0) continue;
        const int peer = accept(fd, nullptr, nullptr);
        if (peer < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            if (g_stop) break;
            std::perror("slime_server: accept");
            break;
        }
        if (clients >= max_clients) {
            close(peer);
            continue;
        }
        ++clients;
        try {
            std::thread(session, peer).detach();
        } catch (const std::system_error& e) {
            std::fprintf(stderr, "Slime thread error: %s\n", e.what());
            --clients;
            close(peer);
        }
    }
    close(fd);
    cpu_slots.wake_all();
    cuda_slots.wake_all();
    for (int i = 0; i < 200 && clients > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return 0;
}
