#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "oai_internal.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

bool oai_net_global_init(void) {
#if defined(_WIN32)
    static bool s_inited = false;
    if (!s_inited) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            return false;
        }
        s_inited = true;
    }
#endif
    return true;
}

bool oai_net_listen(const char *host, uint16_t port, oai_socket *out_sock,
                    uint16_t *out_bound_port, char *err_msg, size_t err_cap) {
    if (out_sock) *out_sock = OAI_INVALID_SOCKET;
    if (out_bound_port) *out_bound_port = 0U;
    if (!host || !host[0] || !out_sock) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "invalid host/socket args");
        return false;
    }
    if (!oai_net_global_init()) {
        if (err_msg && err_cap > 0U) snprintf(err_msg, err_cap, "socket subsystem init failed");
        return false;
    }

    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    struct addrinfo *res = nullptr;
    int grc = getaddrinfo(host, port_str, &hints, &res);
    if (grc != 0 || !res) {
        if (err_msg && err_cap > 0U) {
            snprintf(err_msg, err_cap, "failed resolving '%s:%u'", host, (unsigned)port);
        }
        return false;
    }

    oai_socket lsock = OAI_INVALID_SOCKET;
    int last_err = 0;
    for (struct addrinfo *ai = res; ai != nullptr; ai = ai->ai_next) {
#if defined(_WIN32)
        SOCKET s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == INVALID_SOCKET) {
            last_err = (int)WSAGetLastError();
            continue;
        }
        BOOL yes = TRUE;
        (void)setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));
        if (bind(s, ai->ai_addr, (int)ai->ai_addrlen) == 0 && listen(s, 64) == 0) {
            lsock = (oai_socket)s;
            break;
        }
        last_err = (int)WSAGetLastError();
        closesocket(s);
#else
        int s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s < 0) {
            last_err = errno;
            continue;
        }
        int yes = 1;
        (void)setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (bind(s, ai->ai_addr, ai->ai_addrlen) == 0 && listen(s, 64) == 0) {
            lsock = (oai_socket)s;
            break;
        }
        last_err = errno;
        close(s);
#endif
    }
    freeaddrinfo(res);

    if (lsock == OAI_INVALID_SOCKET) {
        if (err_msg && err_cap > 0U) {
            snprintf(err_msg, err_cap, "failed binding %s:%u (err=%d)", host, (unsigned)port,
                     last_err);
        }
        return false;
    }

    uint16_t bound = port;
    struct sockaddr_storage ss;
    socklen_t sslen = (socklen_t)sizeof(ss);
#if defined(_WIN32)
    if (getsockname((SOCKET)lsock, (struct sockaddr *)&ss, &sslen) == 0) {
#else
    if (getsockname((int)lsock, (struct sockaddr *)&ss, &sslen) == 0) {
#endif
        if (ss.ss_family == AF_INET) {
            bound = ntohs(((const struct sockaddr_in *)&ss)->sin_port);
        } else if (ss.ss_family == AF_INET6) {
            bound = ntohs(((const struct sockaddr_in6 *)&ss)->sin6_port);
        }
    }

    *out_sock = lsock;
    if (out_bound_port) *out_bound_port = bound;
    return true;
}

int oai_net_accept_nb(oai_socket listen_sock, oai_socket *out_client) {
    if (out_client) *out_client = OAI_INVALID_SOCKET;
    if (listen_sock == OAI_INVALID_SOCKET || !out_client) {
        return -1;
    }
#if defined(_WIN32)
    SOCKET cs = accept((SOCKET)listen_sock, nullptr, nullptr);
    if (cs == INVALID_SOCKET) {
        int e = (int)WSAGetLastError();
        return (e == WSAEWOULDBLOCK) ? 0 : -1;
    }
    *out_client = (oai_socket)cs;
    return 1;
#else
    for (;;) {
        int cs = accept((int)listen_sock, nullptr, nullptr);
        if (cs < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
            return -1;
        }
        *out_client = (oai_socket)cs;
        return 1;
    }
#endif
}

int oai_net_accept_poll(oai_socket listen_sock, int timeout_ms, oai_socket *out_client) {
    if (out_client) *out_client = OAI_INVALID_SOCKET;
    if (listen_sock == OAI_INVALID_SOCKET || !out_client) {
        return -1;
    }
#if defined(_WIN32)
    WSAPOLLFD pfd = {.fd = (SOCKET)listen_sock, .events = POLLRDNORM, .revents = 0};
    int prc = WSAPoll(&pfd, 1U, timeout_ms);
    if (prc == 0) return 0;
    if (prc < 0 || (pfd.revents & (POLLERR | POLLNVAL)) != 0) return -1;
    SOCKET cs = accept((SOCKET)listen_sock, nullptr, nullptr);
    if (cs == INVALID_SOCKET) return -1;
    *out_client = (oai_socket)cs;
    return 1;
#else
    struct pollfd pfd = {.fd = (int)listen_sock, .events = POLLIN, .revents = 0};
    int prc = poll(&pfd, 1U, timeout_ms);
    if (prc == 0) return 0;
    if (prc < 0) {
        return (errno == EINTR) ? 0 : -1;
    }
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
        return -1;
    }
    int cs = accept((int)listen_sock, nullptr, nullptr);
    if (cs < 0) {
        return (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) ? 0 : -1;
    }
    *out_client = (oai_socket)cs;
    return 1;
#endif
}

void oai_net_configure_client(oai_socket sock, int recv_timeout_ms) {
    if (sock == OAI_INVALID_SOCKET) {
        return;
    }
#if defined(_WIN32)
    BOOL nodelay = TRUE;
    (void)setsockopt((SOCKET)sock, IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay,
                     sizeof(nodelay));
    DWORD tv = (DWORD)(recv_timeout_ms > 0 ? recv_timeout_ms : 30000);
    (void)setsockopt((SOCKET)sock, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, sizeof(tv));
    (void)setsockopt((SOCKET)sock, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv, sizeof(tv));
#else
    int nodelay = 1;
    (void)setsockopt((int)sock, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
    struct timeval tv = {
        .tv_sec = (recv_timeout_ms > 0 ? recv_timeout_ms : 30000) / 1000,
        .tv_usec = ((recv_timeout_ms > 0 ? recv_timeout_ms : 30000) % 1000) * 1000,
    };
    (void)setsockopt((int)sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)setsockopt((int)sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

bool oai_net_set_nonblock(oai_socket sock, bool nonblock) {
    if (sock == OAI_INVALID_SOCKET) {
        return false;
    }
#if defined(_WIN32)
    u_long mode = nonblock ? 1UL : 0UL;
    return ioctlsocket((SOCKET)sock, FIONBIO, &mode) == 0;
#else
    int flags = fcntl((int)sock, F_GETFL, 0);
    if (flags < 0) return false;
    if (nonblock) flags |= O_NONBLOCK;
    else flags &= ~O_NONBLOCK;
    return fcntl((int)sock, F_SETFL, flags) == 0;
#endif
}

ptrdiff_t oai_net_recv(oai_socket sock, void *dst, size_t cap) {
    if (sock == OAI_INVALID_SOCKET || !dst || cap == 0U) {
        return -1;
    }
#if defined(_WIN32)
    int n = recv((SOCKET)sock, (char *)dst, (int)(cap > 65536U ? 65536U : cap), 0);
    return (ptrdiff_t)n;
#else
    for (;;) {
        ssize_t n = recv((int)sock, dst, cap, 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        return (ptrdiff_t)n;
    }
#endif
}

ptrdiff_t oai_net_recv_nb(oai_socket sock, void *dst, size_t cap) {
    if (sock == OAI_INVALID_SOCKET || !dst || cap == 0U) {
        return -2;
    }
#if defined(_WIN32)
    int n = recv((SOCKET)sock, (char *)dst, (int)(cap > 65536U ? 65536U : cap), 0);
    if (n > 0) return (ptrdiff_t)n;
    if (n == 0) return 0;
    int e = (int)WSAGetLastError();
    return (e == WSAEWOULDBLOCK) ? -1 : -2;
#else
    for (;;) {
        ssize_t n = recv((int)sock, dst, cap, MSG_DONTWAIT);
        if (n > 0) return (ptrdiff_t)n;
        if (n == 0) return 0;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) return -1;
        return -2;
    }
#endif
}

bool oai_net_send_all(oai_socket sock, const void *src, size_t len) {
    if (sock == OAI_INVALID_SOCKET || (len > 0U && !src)) {
        return false;
    }
    const uint8_t *p = (const uint8_t *)src;
    size_t sent = 0U;
    while (sent < len) {
#if defined(_WIN32)
        size_t rem = len - sent;
        int chunk = (rem > 65536U) ? 65536 : (int)rem;
        int n = send((SOCKET)sock, (const char *)(p + sent), chunk, 0);
        if (n < 0) {
            if (WSAGetLastError() == WSAEWOULDBLOCK) {
                WSAPOLLFD pfd = {.fd = (SOCKET)sock, .events = POLLWRNORM, .revents = 0};
                int prc = WSAPoll(&pfd, 1U, OAI_RECV_TIMEOUT_MS);
                if (prc > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) continue;
            }
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
#else
        ssize_t n = send((int)sock, p + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                struct pollfd pfd = {.fd = (int)sock, .events = POLLOUT, .revents = 0};
                int prc = poll(&pfd, 1U, OAI_RECV_TIMEOUT_MS);
                if (prc > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) continue;
                if (prc < 0 && errno == EINTR) continue;
            }
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
#endif
    }
    return true;
}

int oai_net_poll(oai_poll_item *items, size_t count, int timeout_ms) {
    if (!items || count == 0U) {
        return 0;
    }
#if defined(_WIN32)
    WSAPOLLFD stack_pfds[64];
    WSAPOLLFD *pfds = stack_pfds;
    if (count > 64U) {
        pfds = (WSAPOLLFD *)malloc(count * sizeof(*pfds));
        if (!pfds) return -1;
    }
    for (size_t i = 0U; i < count; ++i) {
        pfds[i].fd = (SOCKET)items[i].fd;
        pfds[i].events = (items[i].events & OAI_POLL_IN) ? POLLRDNORM : 0;
        pfds[i].revents = 0;
    }
    int prc = WSAPoll(pfds, (ULONG)count, timeout_ms);
    if (prc >= 0) {
        for (size_t i = 0U; i < count; ++i) {
            uint32_t rev = 0U;
            if ((pfds[i].revents & POLLRDNORM) != 0) rev |= OAI_POLL_IN;
            if ((pfds[i].revents & (POLLERR | POLLNVAL)) != 0) rev |= OAI_POLL_ERR;
            if ((pfds[i].revents & POLLHUP) != 0) rev |= OAI_POLL_HUP;
            items[i].revents = rev;
        }
    }
    if (pfds != stack_pfds) free(pfds);
    return prc;
#else
    struct pollfd stack_pfds[64];
    struct pollfd *pfds = stack_pfds;
    if (count > 64U) {
        pfds = (struct pollfd *)malloc(count * sizeof(*pfds));
        if (!pfds) return -1;
    }
    short in_ev = POLLIN;
#ifdef POLLRDHUP
    in_ev |= POLLRDHUP;
#endif
    for (size_t i = 0U; i < count; ++i) {
        pfds[i].fd = (int)items[i].fd;
        pfds[i].events = (items[i].events & OAI_POLL_IN) ? in_ev : 0;
        pfds[i].revents = 0;
    }
    int prc;
    do {
        prc = poll(pfds, (nfds_t)count, timeout_ms);
    } while (prc < 0 && errno == EINTR);
    if (prc >= 0) {
        for (size_t i = 0U; i < count; ++i) {
            uint32_t rev = 0U;
            if ((pfds[i].revents & POLLIN) != 0) rev |= OAI_POLL_IN;
            if ((pfds[i].revents & (POLLERR | POLLNVAL)) != 0) rev |= OAI_POLL_ERR;
            if ((pfds[i].revents & POLLHUP) != 0) rev |= OAI_POLL_HUP;
#ifdef POLLRDHUP
            if ((pfds[i].revents & POLLRDHUP) != 0) rev |= OAI_POLL_HUP;
#endif
            items[i].revents = rev;
        }
    }
    if (pfds != stack_pfds) free(pfds);
    return prc;
#endif
}

struct oai_wakeup {
    oai_socket rfd;
    oai_socket wfd;
};

bool oai_wakeup_create(oai_wakeup **out_w) {
    if (!out_w) return false;
    *out_w = nullptr;
    oai_wakeup *w = (oai_wakeup *)calloc(1U, sizeof(*w));
    if (!w) return false;
    w->rfd = OAI_INVALID_SOCKET;
    w->wfd = OAI_INVALID_SOCKET;
#if defined(_WIN32)
    oai_socket ls = OAI_INVALID_SOCKET;
    uint16_t port = 0U;
    if (!oai_net_listen("127.0.0.1", 0U, &ls, &port, nullptr, 0U)) {
        free(w);
        return false;
    }
    SOCKET c = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (c == INVALID_SOCKET || connect(c, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        if (c != INVALID_SOCKET) closesocket(c);
        oai_net_shutdown_close(ls);
        free(w);
        return false;
    }
    SOCKET s = accept((SOCKET)ls, nullptr, nullptr);
    oai_net_shutdown_close(ls);
    if (s == INVALID_SOCKET) {
        closesocket(c);
        free(w);
        return false;
    }
    w->rfd = (oai_socket)s;
    w->wfd = (oai_socket)c;
    (void)oai_net_set_nonblock(w->rfd, true);
    (void)oai_net_set_nonblock(w->wfd, true);
#else
    int fds[2] = {-1, -1};
    if (pipe(fds) != 0) {
        free(w);
        return false;
    }
    w->rfd = (oai_socket)fds[0];
    w->wfd = (oai_socket)fds[1];
    (void)oai_net_set_nonblock(w->rfd, true);
    (void)oai_net_set_nonblock(w->wfd, true);
#endif
    *out_w = w;
    return true;
}

void oai_wakeup_destroy(oai_wakeup *w) {
    if (!w) return;
#if defined(_WIN32)
    oai_net_shutdown_close(w->rfd);
    oai_net_shutdown_close(w->wfd);
#else
    if (w->rfd != OAI_INVALID_SOCKET) close((int)w->rfd);
    if (w->wfd != OAI_INVALID_SOCKET) close((int)w->wfd);
#endif
    free(w);
}

oai_socket oai_wakeup_poll_fd(const oai_wakeup *w) {
    return w ? w->rfd : OAI_INVALID_SOCKET;
}

void oai_wakeup_signal(oai_wakeup *w) {
    if (!w || w->wfd == OAI_INVALID_SOCKET) return;
    char b = 1;
#if defined(_WIN32)
    (void)send((SOCKET)w->wfd, &b, 1, 0);
#else
    (void)write((int)w->wfd, &b, 1U);
#endif
}

void oai_wakeup_drain(oai_wakeup *w) {
    if (!w || w->rfd == OAI_INVALID_SOCKET) return;
    char buf[64];
#if defined(_WIN32)
    while (recv((SOCKET)w->rfd, buf, (int)sizeof(buf), 0) > 0) {}
#else
    while (read((int)w->rfd, buf, sizeof(buf)) > 0) {}
#endif
}

bool oai_net_peer_closed(oai_socket sock) {
    if (sock == OAI_INVALID_SOCKET) {
        return true;
    }
#if defined(_WIN32)
    WSAPOLLFD pfd = {.fd = (SOCKET)sock, .events = POLLRDNORM, .revents = 0};
    int prc = WSAPoll(&pfd, 1U, 0);
    if (prc <= 0) return prc < 0;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
    if ((pfd.revents & POLLRDNORM) != 0) {
        char b = 0;
        int n = recv((SOCKET)sock, &b, 1, MSG_PEEK);
        return n <= 0;
    }
    return false;
#else
    short ev = POLLIN;
#ifdef POLLRDHUP
    ev |= POLLRDHUP;
#endif
    struct pollfd pfd = {.fd = (int)sock, .events = ev, .revents = 0};
    int prc = poll(&pfd, 1U, 0);
    if (prc <= 0) return false;
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return true;
#ifdef POLLRDHUP
    if ((pfd.revents & POLLRDHUP) != 0) return true;
#endif
    if ((pfd.revents & POLLIN) != 0) {
        char b = 0;
        ssize_t n = recv((int)sock, &b, 1U, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
#endif
}

void oai_net_shutdown(oai_socket sock) {
    if (sock == OAI_INVALID_SOCKET) {
        return;
    }
#if defined(_WIN32)
    (void)shutdown((SOCKET)sock, SD_BOTH);
#else
    (void)shutdown((int)sock, SHUT_RDWR);
#endif
}

void oai_net_shutdown_close(oai_socket sock) {
    if (sock == OAI_INVALID_SOCKET) {
        return;
    }
#if defined(_WIN32)
    (void)shutdown((SOCKET)sock, SD_BOTH);
    closesocket((SOCKET)sock);
#else
    (void)shutdown((int)sock, SHUT_RDWR);
    close((int)sock);
#endif
}

uint64_t oai_monotonic_ns(void) {
#if defined(_WIN32)
    static LARGE_INTEGER s_freq = {0};
    if (s_freq.QuadPart == 0) {
        QueryPerformanceFrequency(&s_freq);
    }
    LARGE_INTEGER now = {0};
    QueryPerformanceCounter(&now);
    return (uint64_t)(((double)now.QuadPart * 1e9) / (double)s_freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
#endif
}

uint64_t velri_oai_monotonic_ns(void) { return oai_monotonic_ns(); }

int64_t oai_unix_time_sec(void) { return (int64_t)time(nullptr); }

/* ---- Portable Thread / Mutex / Condvar ---- */

#if defined(_WIN32)

struct oai_thread {
    HANDLE handle;
    oai_thread_fn fn;
    void *arg;
};
struct oai_mutex {
    SRWLOCK lock;
};
struct oai_cond {
    CONDITION_VARIABLE cv;
};

static DWORD WINAPI oai_win_tramp(LPVOID raw) {
    oai_thread *t = (oai_thread *)raw;
    t->fn(t->arg);
    return 0U;
}

bool oai_thread_spawn(oai_thread **out_t, oai_thread_fn fn, void *arg) {
    if (!out_t || !fn) return false;
    *out_t = nullptr;
    oai_thread *t = (oai_thread *)calloc(1U, sizeof(*t));
    if (!t) return false;
    t->fn = fn;
    t->arg = arg;
    t->handle = CreateThread(nullptr, 0U, oai_win_tramp, t, 0U, nullptr);
    if (!t->handle) {
        free(t);
        return false;
    }
    *out_t = t;
    return true;
}

void oai_thread_join(oai_thread *t) {
    if (!t) return;
    if (t->handle) {
        WaitForSingleObject(t->handle, INFINITE);
        CloseHandle(t->handle);
    }
    free(t);
}

bool oai_mutex_create(oai_mutex **out_m) {
    if (!out_m) return false;
    oai_mutex *m = (oai_mutex *)calloc(1U, sizeof(*m));
    if (!m) return false;
    InitializeSRWLock(&m->lock);
    *out_m = m;
    return true;
}
void oai_mutex_destroy(oai_mutex *m) { free(m); }
void oai_mutex_lock(oai_mutex *m) { AcquireSRWLockExclusive(&m->lock); }
void oai_mutex_unlock(oai_mutex *m) { ReleaseSRWLockExclusive(&m->lock); }

bool oai_cond_create(oai_cond **out_c) {
    if (!out_c) return false;
    oai_cond *c = (oai_cond *)calloc(1U, sizeof(*c));
    if (!c) return false;
    InitializeConditionVariable(&c->cv);
    *out_c = c;
    return true;
}
void oai_cond_destroy(oai_cond *c) { free(c); }
void oai_cond_wait(oai_cond *c, oai_mutex *m) {
    SleepConditionVariableSRW(&c->cv, &m->lock, INFINITE, 0U);
}
void oai_cond_signal(oai_cond *c) { WakeConditionVariable(&c->cv); }
void oai_cond_broadcast(oai_cond *c) { WakeAllConditionVariable(&c->cv); }

#else

struct oai_thread {
    pthread_t handle;
    oai_thread_fn fn;
    void *arg;
};
struct oai_mutex {
    pthread_mutex_t lock;
};
struct oai_cond {
    pthread_cond_t cv;
};

static void *oai_posix_tramp(void *raw) {
    oai_thread *t = (oai_thread *)raw;
    t->fn(t->arg);
    return nullptr;
}

bool oai_thread_spawn(oai_thread **out_t, oai_thread_fn fn, void *arg) {
    if (!out_t || !fn) return false;
    *out_t = nullptr;
    oai_thread *t = (oai_thread *)calloc(1U, sizeof(*t));
    if (!t) return false;
    t->fn = fn;
    t->arg = arg;
    if (pthread_create(&t->handle, nullptr, oai_posix_tramp, t) != 0) {
        free(t);
        return false;
    }
    *out_t = t;
    return true;
}

void oai_thread_join(oai_thread *t) {
    if (!t) return;
    (void)pthread_join(t->handle, nullptr);
    free(t);
}

bool oai_mutex_create(oai_mutex **out_m) {
    if (!out_m) return false;
    *out_m = nullptr;
    oai_mutex *m = (oai_mutex *)calloc(1U, sizeof(*m));
    if (!m) return false;
    if (pthread_mutex_init(&m->lock, nullptr) != 0) {
        free(m);
        return false;
    }
    *out_m = m;
    return true;
}

void oai_mutex_destroy(oai_mutex *m) {
    if (!m) return;
    pthread_mutex_destroy(&m->lock);
    free(m);
}
void oai_mutex_lock(oai_mutex *m) { pthread_mutex_lock(&m->lock); }
void oai_mutex_unlock(oai_mutex *m) { pthread_mutex_unlock(&m->lock); }

bool oai_cond_create(oai_cond **out_c) {
    if (!out_c) return false;
    *out_c = nullptr;
    oai_cond *c = (oai_cond *)calloc(1U, sizeof(*c));
    if (!c) return false;
    if (pthread_cond_init(&c->cv, nullptr) != 0) {
        free(c);
        return false;
    }
    *out_c = c;
    return true;
}

void oai_cond_destroy(oai_cond *c) {
    if (!c) return;
    pthread_cond_destroy(&c->cv);
    free(c);
}
void oai_cond_wait(oai_cond *c, oai_mutex *m) { pthread_cond_wait(&c->cv, &m->lock); }
void oai_cond_signal(oai_cond *c) { pthread_cond_signal(&c->cv); }
void oai_cond_broadcast(oai_cond *c) { pthread_cond_broadcast(&c->cv); }

#endif
