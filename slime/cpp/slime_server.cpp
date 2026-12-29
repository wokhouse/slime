// Slime on a trusted tailnet. SLT1 + u32 op + u32 size + payload in;
// u32 size + payload out (UTF-8 health or binary SLR1). All integers LE.
#include "slime_capi.h"
#include "slime_wire.hpp"

#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <omp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cstdio>
#include <memory>
#include <string_view>
#include <thread>

namespace {
static_assert(std::endian::native == std::endian::little, "slime_wire.hpp requires LE");
constexpr uint32_t max_frame = 64 * 1024 * 1024;
constexpr unsigned max_clients = 32;
std::atomic<unsigned> clients{0};

bool read_all(int fd, uint8_t* dst, size_t len) {
    while (len) {
        const ssize_t n = recv(fd, dst, len, 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        dst += n;
        len -= n;
    }
    return true;
}

bool write_all(int fd, const uint8_t* src, size_t len, int flags = 0) {
    while (len) {
        const ssize_t n = send(fd, src, len, flags | MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        src += n;
        len -= n;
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
    while (read_all(fd, header, sizeof header)) {
        if (std::memcmp(header, "SLT1", 4)) return;
        slime::wire::Reader r{header, sizeof header, 4};
        const auto op = r.u32();
        const auto size = r.u32();
        if (op == 0 && size == 0) {
            const auto health = std::string("OK:") + slime_version_string() + ":"
                              + std::to_string(omp_get_max_threads())
                              + ":cuda=" + std::to_string(slime_has_cuda());
            if (!reply(fd, reinterpret_cast<const uint8_t*>(health.data()), health.size())) return;
            continue;
        }
        if ((op != 1 && op != 2) || size > max_frame) return;
        request.resize(size);
        if (!read_all(fd, request.data(), size)) return;
        uint8_t* out = nullptr;
        size_t len = 0;
        // Nonzero status may still carry an encoded diagnostic. Forward it too.
        if (op == 1) {
            slime_solve_binary(request.data(), size, &out, &len);
        } else {
            slime_physarum_solve_binary(request.data(), size, &out, &len);
        }
        std::unique_ptr<uint8_t, decltype(&slime_free_buffer)> owned(out, slime_free_buffer);
        if (!out || !reply(fd, out, len)) return;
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
} // namespace

int main(int argc, char** argv) {
    const char* host = argc > 1 ? argv[1] : "100.73.247.126";
    const std::string_view arg = argc > 2 ? argv[2] : "8741";
    uint16_t port = 0;
    const auto parsed = std::from_chars(arg.data(), arg.data() + arg.size(), port);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    if (argc > 3 || parsed.ec != std::errc{} || parsed.ptr != arg.data() + arg.size()
        || !port || inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        std::fprintf(stderr, "usage: %s [bind_ipv4 [port]]\n", argv[0]);
        return 2;
    }
    addr.sin_port = htons(port);
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    const int on = 1;
    if (fd < 0 || setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof on) ||
        bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) || listen(fd, max_clients)) {
        std::perror("slime_server: listen");
        return 1;
    }
    std::fprintf(stderr, "%s listening on %s:%u\n", slime_version_string(), host, unsigned(port));
    for (;;) {
        const int peer = accept(fd, nullptr, nullptr);
        if (peer < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            std::perror("slime_server: accept");
            return 1;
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
}
