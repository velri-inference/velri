#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#elif !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if defined(__APPLE__) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE /* pthread_get_stackaddr_np / pthread_get_stacksize_np */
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

#if defined(_WIN32)
typedef SOCKET oai_nsock;
#define OAI_NSOCK_BAD INVALID_SOCKET
#define OAI_TO_NSOCK(s) ((SOCKET)(s))
#define OAI_SOCK_CLOSE(s) closesocket(s)
#define OAI_SOCK_SHUT_RDWR SD_BOTH
#define OAI_SOCK_ERR() ((int)WSAGetLastError())
#define OAI_IS_EINTR(e) false
#define OAI_IS_WOULDBLOCK(e) ((e) == WSAEWOULDBLOCK)
#define OAI_POLLFD WSAPOLLFD
#define OAI_POLL_CALL(p, n, t) WSAPoll((p), (ULONG)(n), (t))
#define OAI_POLL_IN_EV POLLRDNORM
#define OAI_POLL_OUT_EV POLLWRNORM
#define OAI_POLL_RDHUP_EV 0
#define OAI_SEND_FLAGS 0
#define OAI_RECV_NB_FLAGS 0
#define OAI_ADDRLEN(x) ((int)(x))
#else
typedef int oai_nsock;
#define OAI_NSOCK_BAD (-1)
#define OAI_TO_NSOCK(s) ((int)(s))
#define OAI_SOCK_CLOSE(s) close(s)
#define OAI_SOCK_SHUT_RDWR SHUT_RDWR
#define OAI_SOCK_ERR() (errno)
#define OAI_IS_EINTR(e) ((e) == EINTR)
#define OAI_IS_WOULDBLOCK(e) ((e) == EAGAIN || (e) == EWOULDBLOCK)
#define OAI_POLLFD struct pollfd
#define OAI_POLL_CALL(p, n, t) poll((p), (nfds_t)(n), (t))
#define OAI_POLL_IN_EV POLLIN
#define OAI_POLL_OUT_EV POLLOUT
#ifdef POLLRDHUP
#define OAI_POLL_RDHUP_EV POLLRDHUP
#else
#define OAI_POLL_RDHUP_EV 0
#endif
#define OAI_SEND_FLAGS MSG_NOSIGNAL
#define OAI_RECV_NB_FLAGS MSG_DONTWAIT
#define OAI_ADDRLEN(x) (x)
#endif

static int oai_poll_retry(OAI_POLLFD *pfds, size_t count, int timeout_ms) {
    int prc;
    do {
        prc = OAI_POLL_CALL(pfds, count, timeout_ms);
    } while (prc < 0 && OAI_IS_EINTR(OAI_SOCK_ERR()));
    return prc;
}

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
        oai_nsock s = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (s == OAI_NSOCK_BAD) {
            last_err = OAI_SOCK_ERR();
            continue;
        }
        int yes = 1;
        (void)setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));
        if (bind(s, ai->ai_addr, OAI_ADDRLEN(ai->ai_addrlen)) == 0 && listen(s, 64) == 0) {
            lsock = (oai_socket)s;
            break;
        }
        last_err = OAI_SOCK_ERR();
        OAI_SOCK_CLOSE(s);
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
    if (getsockname(OAI_TO_NSOCK(lsock), (struct sockaddr *)&ss, &sslen) == 0) {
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
    if (listen_sock == OAI_INVALID_SOCKET || !out_client) return -1;
    for (;;) {
        oai_nsock cs = accept(OAI_TO_NSOCK(listen_sock), nullptr, nullptr);
        if (cs == OAI_NSOCK_BAD) {
            int e = OAI_SOCK_ERR();
            if (OAI_IS_EINTR(e)) continue;
            return OAI_IS_WOULDBLOCK(e) ? 0 : -1;
        }
        *out_client = (oai_socket)cs;
        return 1;
    }
}

void oai_net_configure_client(oai_socket sock) {
    if (sock == OAI_INVALID_SOCKET) return;
    int nodelay = 1;
    (void)setsockopt(OAI_TO_NSOCK(sock), IPPROTO_TCP, TCP_NODELAY, (const char *)&nodelay,
                     sizeof(nodelay));
}

bool oai_net_set_nonblock(oai_socket sock, bool nonblock) {
    if (sock == OAI_INVALID_SOCKET) return false;
#if defined(_WIN32)
    u_long mode = nonblock ? 1UL : 0UL;
    return ioctlsocket((SOCKET)sock, FIONBIO, &mode) == 0;
#else
    int flags = fcntl((int)sock, F_GETFL, 0);
    if (flags < 0) return false;
    flags = nonblock ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return fcntl((int)sock, F_SETFL, flags) == 0;
#endif
}

ptrdiff_t oai_net_recv_nb(oai_socket sock, void *dst, size_t cap) {
    if (sock == OAI_INVALID_SOCKET || !dst || cap == 0U) return -2;
    for (;;) {
#if defined(_WIN32)
        int n = recv((SOCKET)sock, (char *)dst, (int)(cap > 65536U ? 65536U : cap), 0);
#else
        ssize_t n = recv((int)sock, dst, cap, OAI_RECV_NB_FLAGS);
#endif
        if (n >= 0) return (ptrdiff_t)n;
        int e = OAI_SOCK_ERR();
        if (OAI_IS_EINTR(e)) continue;
        return OAI_IS_WOULDBLOCK(e) ? -1 : -2;
    }
}

bool oai_net_send_all(oai_socket sock, const void *src, size_t len) {
    if (sock == OAI_INVALID_SOCKET || (len > 0U && !src)) return false;
    const uint8_t *p = (const uint8_t *)src;
    size_t sent = 0U;
    while (sent < len) {
        size_t rem = len - sent;
#if defined(_WIN32)
        int n = send((SOCKET)sock, (const char *)(p + sent), (rem > 65536U) ? 65536 : (int)rem, 0);
#else
        ssize_t n = send((int)sock, p + sent, rem, OAI_SEND_FLAGS);
#endif
        if (n < 0) {
            int e = OAI_SOCK_ERR();
            if (OAI_IS_EINTR(e)) continue;
            if (OAI_IS_WOULDBLOCK(e)) {
                OAI_POLLFD pfd = {.fd = OAI_TO_NSOCK(sock), .events = OAI_POLL_OUT_EV, .revents = 0};
                int prc = oai_poll_retry(&pfd, 1U, OAI_SEND_STALL_TIMEOUT_MS);
                if (prc > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0) continue;
            }
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

int oai_net_poll(oai_poll_item *items, size_t count, int timeout_ms) {
    if (!items || count == 0U) return 0;
    OAI_POLLFD stack_pfds[64];
    OAI_POLLFD *pfds = stack_pfds;
    if (count > 64U) {
        pfds = (OAI_POLLFD *)malloc(count * sizeof(*pfds));
        if (!pfds) return -1;
    }
    const short in_ev = (short)(OAI_POLL_IN_EV | OAI_POLL_RDHUP_EV);
    for (size_t i = 0U; i < count; ++i) {
        pfds[i].fd = OAI_TO_NSOCK(items[i].fd);
        pfds[i].events = (items[i].events & OAI_POLL_IN) ? in_ev : 0;
        pfds[i].revents = 0;
    }
    int prc = oai_poll_retry(pfds, count, timeout_ms);
    if (prc >= 0) {
        for (size_t i = 0U; i < count; ++i) {
            uint32_t rev = 0U;
            if ((pfds[i].revents & OAI_POLL_IN_EV) != 0) rev |= OAI_POLL_IN;
            if ((pfds[i].revents & (POLLERR | POLLNVAL)) != 0) rev |= OAI_POLL_ERR;
            if ((pfds[i].revents & (POLLHUP | OAI_POLL_RDHUP_EV)) != 0) rev |= OAI_POLL_HUP;
            items[i].revents = rev;
        }
    }
    if (pfds != stack_pfds) free(pfds);
    return prc;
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
    if (write((int)w->wfd, &b, 1U) < 0) {}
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
    if (sock == OAI_INVALID_SOCKET) return true;
    OAI_POLLFD pfd = {
        .fd = OAI_TO_NSOCK(sock),
        .events = (short)(OAI_POLL_IN_EV | OAI_POLL_RDHUP_EV),
        .revents = 0,
    };
    int prc = OAI_POLL_CALL(&pfd, 1U, 0);
    if (prc <= 0) {
#if defined(_WIN32)
        return prc < 0;
#else
        return false;
#endif
    }
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL | OAI_POLL_RDHUP_EV)) != 0) return true;
    if ((pfd.revents & OAI_POLL_IN_EV) != 0) {
        char b = 0;
        ptrdiff_t n = (ptrdiff_t)recv(OAI_TO_NSOCK(sock), &b, 1, MSG_PEEK | OAI_RECV_NB_FLAGS);
        if (n == 0) return true;
        if (n < 0) {
            int e = OAI_SOCK_ERR();
            return !OAI_IS_WOULDBLOCK(e) && !OAI_IS_EINTR(e);
        }
    }
    return false;
}

void oai_net_shutdown(oai_socket sock) {
    if (sock != OAI_INVALID_SOCKET) (void)shutdown(OAI_TO_NSOCK(sock), OAI_SOCK_SHUT_RDWR);
}

void oai_net_shutdown_close(oai_socket sock) {
    if (sock == OAI_INVALID_SOCKET) return;
    (void)shutdown(OAI_TO_NSOCK(sock), OAI_SOCK_SHUT_RDWR);
    OAI_SOCK_CLOSE(OAI_TO_NSOCK(sock));
}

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

bool oai_thread_spawn_sized(oai_thread **out_t, oai_thread_fn fn, void *arg, size_t stack_bytes) {
    if (!out_t || !fn || stack_bytes == 0U || stack_bytes > (size_t)UINT32_MAX) return false;
    *out_t = nullptr;
    oai_thread *t = (oai_thread *)calloc(1U, sizeof(*t));
    if (!t) return false;
    t->fn = fn;
    t->arg = arg;
    t->handle = CreateThread(nullptr, (SIZE_T)stack_bytes, oai_win_tramp, t,
                             STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (!t->handle) {
        free(t);
        return false;
    }
    *out_t = t;
    return true;
}

bool oai_thread_stack_remaining(size_t *out_bytes) {
    if (!out_bytes) return false;
    ULONG_PTR low = 0U, high = 0U;
    GetCurrentThreadStackLimits(&low, &high); /* reservation, guard pages included in `low` side */
    const uintptr_t here = (uintptr_t)__builtin_frame_address(0);
    if (here <= (uintptr_t)low || here > (uintptr_t)high) return false;
    *out_bytes = (size_t)(here - (uintptr_t)low);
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

bool oai_thread_spawn_sized(oai_thread **out_t, oai_thread_fn fn, void *arg, size_t stack_bytes) {
    if (!out_t || !fn || stack_bytes == 0U) return false;
    *out_t = nullptr;
    oai_thread *t = (oai_thread *)calloc(1U, sizeof(*t));
    if (!t) return false;
    t->fn = fn;
    t->arg = arg;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) {
        free(t);
        return false;
    }
    if (pthread_attr_setstacksize(&attr, stack_bytes) != 0 ||
        pthread_create(&t->handle, &attr, oai_posix_tramp, t) != 0) {
        (void)pthread_attr_destroy(&attr);
        free(t);
        return false;
    }
    (void)pthread_attr_destroy(&attr);
    *out_t = t;
    return true;
}

bool oai_thread_stack_remaining(size_t *out_bytes) {
    if (!out_bytes) return false;
    const uintptr_t here = (uintptr_t)__builtin_frame_address(0);
    uintptr_t low = 0U;
#if defined(__APPLE__)
    pthread_t self = pthread_self();
    const uintptr_t top = (uintptr_t)pthread_get_stackaddr_np(self); /* highest address */
    const size_t size = pthread_get_stacksize_np(self);
    if (top < size) return false;
    low = top - size;
#elif defined(__GLIBC__)
    pthread_attr_t attr;
    if (pthread_getattr_np(pthread_self(), &attr) != 0) return false;
    void *addr = nullptr;
    size_t size = 0U;
    const int rc = pthread_attr_getstack(&attr, &addr, &size); /* lowest address + size */
    (void)pthread_attr_destroy(&attr);
    if (rc != 0 || !addr) return false;
    low = (uintptr_t)addr;
    if (here > low + size) return false;
#else
    (void)here;
    return false;
#endif
    if (here <= low) return false;
    *out_bytes = (size_t)(here - low);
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

bool oai_thread_spawn(oai_thread **out_t, oai_thread_fn fn, void *arg) {
    return oai_thread_spawn_sized(out_t, fn, arg, OAI_THREAD_STACK_BYTES);
}
