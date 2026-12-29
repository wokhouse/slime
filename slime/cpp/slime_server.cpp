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
#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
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
constexpr int kSendTimeoutSec = 60;
constexpr int kPollSliceMs = 250;
constexpr int kDrainTimeoutMs = 10 * 1000;
constexpr int kDrainStepMs = 25;

std::atomic<unsigned> clients{0};
std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free, "g_stop must be lock-free for signal safety");
int g_has_cuda = 0;

std::mutex g_peers_mu;
std::vector<int> g_active_fds;

using WorkerEntry = std::pair<std::thread, std::shared_ptr<std::atomic<bool>>>;

void reap_finished(std::vector<WorkerEntry>& workers) {
    size_t out = 0;
    for (size_t i = 0; i < workers.size(); ++i) {
        if (workers[i].second->load(std::memory_order_acquire)) {
            if (workers[i].first.joinable()) workers[i].first.join();
        } else {
            if (out != i) workers[out] = std::move(workers[i]);
            ++out;
        }
    }
    workers.resize(out);
}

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
        cv_.wait(lock, [&] { return stopped_ || g_stop.load(std::memory_order_relaxed) || count_ > 0; });
        if (stopped_ || g_stop.load(std::memory_order_relaxed)) return false;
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
    void wake_all() {
        {
            std::lock_guard lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    int count_;
    bool stopped_ = false;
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
    g_stop.store(true, std::memory_order_relaxed);
}

void install_signal_handlers() {
    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
    std::signal(SIGPIPE, SIG_IGN);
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
        if (g_stop.load(std::memory_order_relaxed)) return false;
        const int slice = std::min(kPollSliceMs, remaining_ms(end));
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
    const timeval rcv_to{300, 0};
    const timeval snd_to{kSendTimeoutSec, 0};
    if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on) ||
        setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof on) ||
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof rcv_to) ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &snd_to, sizeof snd_to)) return;
    // Best-effort TCP keepalive tuning to reclaim dead peers promptly.
#ifdef TCP_KEEPIDLE
    const int keep_idle = 60;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &keep_idle, sizeof keep_idle);
#endif
#ifdef TCP_KEEPINTVL
    const int keep_intvl = 15;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &keep_intvl, sizeof keep_intvl);
#endif
#ifdef TCP_KEEPCNT
    const int keep_cnt = 4;
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &keep_cnt, sizeof keep_cnt);
#endif

    uint8_t header[12];
    std::vector<uint8_t> request;
    while (!g_stop.load(std::memory_order_relaxed) && read_header(fd, header, sizeof header)) {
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
        if (rc != 0) {
            std::fprintf(stderr, "slime_server: op=%u returned status rc=%d (payload=%uB, reply=%zuB)\n",
                         op, rc, size, len);
        }
        if (g_stop.load(std::memory_order_relaxed)) return;
        if (!reply(fd, out, len)) return;
    }
}

void session(int fd, std::shared_ptr<std::atomic<bool>> done) noexcept {
    try {
        serve(fd);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Slime connection error: %s\n", e.what());
    } catch (...) {
        std::fprintf(stderr, "Slime connection error: unknown exception\n");
    }
    {
        std::lock_guard lock(g_peers_mu);
        auto it = std::find(g_active_fds.begin(), g_active_fds.end(), fd);
        if (it != g_active_fds.end()) g_active_fds.erase(it);
        close(fd);
    }
    clients.fetch_sub(1, std::memory_order_release);
    done->store(true, std::memory_order_release);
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
    std::vector<WorkerEntry> workers;
    while (!g_stop.load(std::memory_order_relaxed)) {
        reap_finished(workers);
        pollfd pfd{fd, POLLIN, 0};
        const int rc = poll(&pfd, 1, kPollSliceMs);
        if (rc < 0) {
            if (errno == EINTR) continue;
            std::perror("slime_server: poll");
            break;
        }
        if (rc == 0) continue;
        const int peer = accept(fd, nullptr, nullptr);
        if (peer < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            if (g_stop.load(std::memory_order_relaxed)) break;
            std::perror("slime_server: accept");
            break;
        }
        reap_finished(workers);
        if (clients.load(std::memory_order_acquire) >= max_clients) {
            std::fprintf(stderr, "slime_server: client cap reached (%u), rejecting peer\n", max_clients);
            close(peer);
            continue;
        }
        std::shared_ptr<std::atomic<bool>> done;
        try {
            done = std::make_shared<std::atomic<bool>>(false);
            workers.reserve(workers.size() + 1);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Slime worker alloc error: %s\n", e.what());
            close(peer);
            continue;
        }
        {
            std::lock_guard lock(g_peers_mu);
            g_active_fds.push_back(peer);
        }
        clients.fetch_add(1, std::memory_order_relaxed);
        try {
            std::thread th(session, peer, done);
            workers.emplace_back(std::move(th), std::move(done));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "Slime thread error: %s\n", e.what());
            clients.fetch_sub(1, std::memory_order_release);
            {
                std::lock_guard lock(g_peers_mu);
                auto it = std::find(g_active_fds.begin(), g_active_fds.end(), peer);
                if (it != g_active_fds.end()) g_active_fds.erase(it);
                close(peer);
            }
        }
    }
    close(fd);
    {
        std::lock_guard lock(g_peers_mu);
        for (int peer_fd : g_active_fds) {
            shutdown(peer_fd, SHUT_RDWR);
        }
    }
    cpu_slots.wake_all();
    cuda_slots.wake_all();
    reap_finished(workers);
    std::fprintf(stderr, "slime_server: shutting down (active_workers=%zu)\n", workers.size());
    const auto drain_deadline = Clock::now() + std::chrono::milliseconds(kDrainTimeoutMs);
    while (!workers.empty()) {
        reap_finished(workers);
        if (workers.empty()) break;
        const auto now = Clock::now();
        if (now >= drain_deadline) break;
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(drain_deadline - now).count();
        std::this_thread::sleep_for(
            std::chrono::milliseconds(std::min<int64_t>(kDrainStepMs, std::max<int64_t>(1, rem))));
    }
    reap_finished(workers);
    if (!workers.empty()) {
        std::fprintf(stderr,
                     "slime_server: drain timed out after %d ms with %zu active worker(s); forcing _Exit(1)\n",
                     kDrainTimeoutMs, workers.size());
        std::fflush(stderr);
        std::_Exit(1);
    }
    std::fprintf(stderr, "slime_server: clean drain complete\n");
    std::fflush(stderr);
    return 0;
}
