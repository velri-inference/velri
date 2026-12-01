#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "velri_oai.h"
#include <velri/velri.h>

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                      \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

#define CHECK_RC(rc, msg)                                                                          \
    do {                                                                                           \
        velri_rc _rc = (rc);                                                                       \
        if (_rc != VELRI_RC_OK) {                                                                  \
            fprintf(stderr, "FAIL [%s:%d]: %s (rc=%d: %s)\n", __FILE__, __LINE__, (msg),           \
                    (int)_rc, velri_rc_str(_rc));                                                  \
            exit(1);                                                                               \
        }                                                                                          \
    } while (0)

static char *http_roundtrip_len(uint16_t port, const char *raw_req, size_t req_len,
                                size_t *out_len) {
    *out_len = 0U;
#if defined(_WIN32)
    SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(s != INVALID_SOCKET, "client socket");
#else
    int s = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(s >= 0, "client socket");
#endif
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    CHECK(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton");
    CHECK(connect(s, (struct sockaddr *)&addr, sizeof(addr)) == 0, "connect to oai server");

    size_t sent = 0U;
    while (sent < req_len) {
        ptrdiff_t n = (ptrdiff_t)send(s, raw_req + sent, req_len - sent, 0);
        CHECK(n > 0, "send request");
        sent += (size_t)n;
    }

    size_t cap = 4096U;
    size_t len = 0U;
    char *resp = (char *)malloc(cap);
    CHECK(resp != nullptr, "alloc resp");
    for (;;) {
        if (len + 2048U >= cap) {
            cap *= 2U;
            resp = (char *)realloc(resp, cap);
            CHECK(resp != nullptr, "realloc resp");
        }
        ptrdiff_t n = (ptrdiff_t)recv(s, resp + len, cap - len - 1U, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    resp[len] = '\0';
    *out_len = len;
#if defined(_WIN32)
    closesocket(s);
#else
    close(s);
#endif
    return resp;
}

static char *http_roundtrip(uint16_t port, const char *raw_req, size_t *out_len) {
    return http_roundtrip_len(port, raw_req, strlen(raw_req), out_len);
}

typedef struct {
    bool saw_plan;
    bool saw_weights;
    bool saw_done;
    uint64_t last_done;
    uint64_t final_total;
} test_progress_rec;

static void test_progress_cb(void *user, velri_prepare_stage stage, uint64_t done, uint64_t total,
                             uint32_t td, uint32_t tt) {
    (void)td;
    (void)tt;
    test_progress_rec *r = (test_progress_rec *)user;
    if (stage == VELRI_PREPARE_STAGE_PLAN) {
        r->saw_plan = true;
    } else if (stage == VELRI_PREPARE_STAGE_WEIGHTS) {
        r->saw_weights = true;
        CHECK(done >= r->last_done, "progress bytes monotonic");
        r->last_done = done;
        r->final_total = total;
    } else if (stage == VELRI_PREPARE_STAGE_DONE) {
        r->saw_done = true;
        CHECK(done == total && total > 0ULL, "progress done == total");
    }
}

typedef struct {
    _Atomic uint32_t count;
    _Atomic uint32_t ok_gen_count;
    _Atomic uint32_t saw_prefill_speed;
    _Atomic uint32_t saw_decode_speed;
} test_req_rec;

static void test_req_cb(void *user, const velri_oai_request_stats *st) {
    test_req_rec *r = (test_req_rec *)user;
    atomic_fetch_add(&r->count, 1U);
    if (st->http_status == 200) {
        atomic_fetch_add(&r->ok_gen_count, 1U);
        if (st->prompt_tokens > 0U && st->prefill_tok_s > 0.0) {
            atomic_fetch_add(&r->saw_prefill_speed, 1U);
        }
        if (st->decode_steps > 0U && st->decode_tok_s > 0.0) {
            atomic_fetch_add(&r->saw_decode_speed, 1U);
        }
    }
}

static void test_server_config_parser(void) {
    const char *j_def = "{\"model\":{\"path\":\"models/test.vtq\"}}";
    velri_server_config sc;
    char err[256] = {0};
    CHECK_RC(velri_config_parse_server(j_def, strlen(j_def), &sc, err, sizeof(err)),
             "parse default server cfg");
    CHECK(strcmp(sc.host, "127.0.0.1") == 0 && sc.port == 8080U &&
              sc.max_concurrent_requests == 1U && strcmp(sc.model_path, "models/test.vtq") == 0,
          "default server config fields");

    const char *j_custom =
        "{\"model\":{\"path\":\"m.vtq\"},"
        "\"server\":{\"host\":\"0.0.0.0\",\"port\":9091,\"max-concurrent-requests\":4}}";
    CHECK_RC(velri_config_parse_server(j_custom, strlen(j_custom), &sc, err, sizeof(err)),
             "parse custom server cfg");
    CHECK(strcmp(sc.host, "0.0.0.0") == 0 && sc.port == 9091U && sc.max_concurrent_requests == 4U,
          "custom server config fields");

    const char *j_bad = "{\"model\":{\"path\":\"m.vtq\"},\"server\":{\"port\":70000}}";
    CHECK(velri_config_parse_server(j_bad, strlen(j_bad), &sc, err, sizeof(err)) != VELRI_RC_OK,
          "reject out-of-range port");
    printf("  [PASS] velri_config_parse_server defaults, overrides, and validation\n");
}

static float *alloc_det(size_t n, uint32_t seed, float bias) {
    float *p = (float *)malloc(n * sizeof(float));
    CHECK(p != nullptr, "alloc weight");
    uint32_t s = seed;
    for (size_t i = 0U; i < n; ++i) {
        s = s * 1664525U + 1013904223U;
        p[i] = bias + ((float)((int32_t)(s >> 16U) - 32768) / 32768.0f) * 0.05f;
    }
    return p;
}

int main(void) {
    printf("Testing Velri OpenAI-Compatible Server Module (`velri_oai`) & Progress API:\n");
    test_server_config_parser();

    /* Build a tiny deterministic GPT-2 + BPE tokenizer for end-to-end HTTP/SSE testing. */
    enum { VOCAB = 16, MAX_POS = 64, HIDDEN = 32, LAYERS = 1, HEADS = 2, FF = 64 };
    const char *only_cpu[] = {"cpu"};
    velri_ctx_options copts = {.backends = only_cpu, .num_backends = 1U};
    velri_ctx *ctx = nullptr;
    CHECK_RC(velri_ctx_create(&copts, &ctx), "create cpu ctx");

    const velri_model_desc md = {
        .arch = VELRI_ARCH_GPT2,
        .vocab_size = VOCAB,
        .max_position_embeddings = MAX_POS,
        .hidden_size = HIDDEN,
        .num_hidden_layers = LAYERS,
        .num_attention_heads = HEADS,
        .num_key_value_heads = HEADS,
        .head_dim = HIDDEN / HEADS,
        .intermediate_size = FF,
        .norm_eps = 1e-5f,
        .hidden_act = VELRI_ACTIVATION_GELU_TANH,
        .tie_word_embeddings = true,
        .weight_type = VELRI_TYPE_F32,
        .qkv_bias = true,
    };
    velri_model *model = nullptr;
    CHECK_RC(velri_model_create_synthetic(ctx, &md, &model), "create model");

    float *bufs[16] = {nullptr};
    int nb = 0;
    struct {
        const char *name;
        size_t n;
        float bias;
    } wspecs[] = {
        {"transformer.wte.weight", VOCAB * HIDDEN, 0.0f},
        {"transformer.wpe.weight", MAX_POS * HIDDEN, 0.0f},
        {"transformer.h.0.ln_1.weight", HIDDEN, 1.0f},
        {"transformer.h.0.ln_1.bias", HIDDEN, 0.0f},
        {"transformer.h.0.attn.c_attn.weight", 3U * HIDDEN * HIDDEN, 0.0f},
        {"transformer.h.0.attn.c_attn.bias", 3U * HIDDEN, 0.0f},
        {"transformer.h.0.attn.c_proj.weight", HIDDEN * HIDDEN, 0.0f},
        {"transformer.h.0.attn.c_proj.bias", HIDDEN, 0.0f},
        {"transformer.h.0.ln_2.weight", HIDDEN, 1.0f},
        {"transformer.h.0.ln_2.bias", HIDDEN, 0.0f},
        {"transformer.h.0.mlp.c_fc.weight", FF * HIDDEN, 0.0f},
        {"transformer.h.0.mlp.c_fc.bias", FF, 0.0f},
        {"transformer.h.0.mlp.c_proj.weight", HIDDEN * FF, 0.0f},
        {"transformer.h.0.mlp.c_proj.bias", HIDDEN, 0.0f},
        {"transformer.ln_f.weight", HIDDEN, 1.0f},
        {"transformer.ln_f.bias", HIDDEN, 0.0f},
    };
    for (size_t i = 0U; i < sizeof(wspecs) / sizeof(wspecs[0]); ++i) {
        bufs[nb] = alloc_det(wspecs[i].n, 100U + (uint32_t)i, wspecs[i].bias);
        CHECK_RC(velri_model_bind_weight(model, wspecs[i].name, bufs[nb],
                                         wspecs[i].n * sizeof(float)),
                 wspecs[i].name);
        nb++;
    }

    test_progress_rec prec = {0};
    velri_program_options popts = {
        .max_ctx = MAX_POS,
        .prefill_chunk_size = 32U,
        .progress_cb = test_progress_cb,
        .progress_ctx = &prec,
    };
    velri_program *prog = nullptr;
    CHECK_RC(velri_program_prepare(ctx, model, &popts, &prog), "prepare prog with progress_cb");
    CHECK(prec.saw_plan && prec.saw_weights && prec.saw_done && prec.final_total > 0ULL,
          "progress callback observed PLAN -> WEIGHTS -> DONE");
    printf("  [PASS] velri_prepare_progress_fn lifecycle (PLAN -> WEIGHTS -> DONE)\n");

    const char *tok_json =
        "{"
        "\"model\":{\"type\":\"BPE\","
        "\"vocab\":{\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello\":7,"
        "\"\\u0120\":8,\"w\":9,\"r\":10,\"d\":11,\"a\":12,\"b\":13,\"!\":14,\"<|endoftext|>\":15},"
        "\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o\"]},"
        "\"added_tokens\":[{\"id\":15,\"content\":\"<|endoftext|>\",\"special\":true}],"
        "\"pre_tokenizer\":{\"type\":\"ByteLevel\"},"
        "\"decoder\":{\"type\":\"ByteLevel\"}"
        "}";
    velri_tokenizer *tok = nullptr;
    char err[256] = {0};
    CHECK_RC(velri_tokenizer_load_from_json(tok_json, strlen(tok_json), &tok, err, sizeof(err)),
             "load tokenizer");

    test_req_rec rrec = {0};
    velri_oai_config ocfg = {
        .host = "127.0.0.1",
        .port = 0U, /* OS ephemeral port */
        .max_concurrent_requests = 2U,
        .model_id = "test-gpt2",
        .on_request = test_req_cb,
        .on_request_ctx = &rrec,
    };
    velri_oai_server *srv = nullptr;
    CHECK_RC(velri_oai_server_create(prog, tok, &ocfg, &srv, err, sizeof(err)), "oai create");
    CHECK_RC(velri_oai_server_start(srv, err, sizeof(err)), "oai start");
    uint16_t port = velri_oai_server_bound_port(srv);
    CHECK(port > 0U, "ephemeral port assigned");

    size_t rlen = 0U;
    /* 1. GET /health */
    char *resp = http_roundtrip(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n", &rlen);
    CHECK(strstr(resp, "200 OK") && strstr(resp, "\"status\":\"ok\"") &&
              strstr(resp, "\"test-gpt2\""),
          "GET /health");
    free(resp);

    /* 2. GET /v1/models & /v1/models/test-gpt2 & 404 */
    resp = http_roundtrip(port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n", &rlen);
    CHECK(strstr(resp, "200 OK") && strstr(resp, "\"object\":\"list\"") &&
              strstr(resp, "\"id\":\"test-gpt2\""),
          "GET /v1/models");
    free(resp);

    resp = http_roundtrip(port, "GET /v1/models/missing HTTP/1.1\r\nHost: localhost\r\n\r\n", &rlen);
    CHECK(strstr(resp, "404 Not Found") != nullptr, "GET /v1/models/missing -> 404");
    free(resp);

    /* 3. OPTIONS CORS preflight */
    resp = http_roundtrip(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n",
                          &rlen);
    CHECK(strstr(resp, "204 No Content") && strstr(resp, "Access-Control-Allow-Origin: *"),
          "OPTIONS CORS");
    free(resp);

    /* 4. POST /v1/completions (sync) */
    const char *c_body =
        "{\"model\":\"test-gpt2\",\"prompt\":\"hello\",\"max_tokens\":5,\"temperature\":0.0}";
    char req_buf[1024];
    snprintf(req_buf, sizeof(req_buf),
             "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(c_body), c_body);
    resp = http_roundtrip(port, req_buf, &rlen);
    CHECK(strstr(resp, "200 OK") && strstr(resp, "\"object\":\"text_completion\"") &&
              strstr(resp, "\"prompt_per_second\"") && strstr(resp, "\"predicted_per_second\""),
          "POST /v1/completions sync");
    free(resp);

    /* 5. POST /v1/completions (SSE stream + include_usage) */
    const char *cs_body =
        "{\"model\":\"test-gpt2\",\"prompt\":\"hello\",\"max_tokens\":4,\"temperature\":0.0,"
        "\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
    snprintf(req_buf, sizeof(req_buf),
             "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(cs_body), cs_body);
    resp = http_roundtrip(port, req_buf, &rlen);
    CHECK(strstr(resp, "200 OK") && strstr(resp, "text/event-stream") &&
              strstr(resp, "data: [DONE]") && strstr(resp, "\"usage\""),
          "POST /v1/completions stream SSE");
    free(resp);

    /* 6. POST /v1/chat/completions (sync + structured content array) */
    const char *ch_body =
        "{\"model\":\"test-gpt2\",\"messages\":[{\"role\":\"user\","
        "\"content\":[{\"type\":\"text\",\"text\":\"hello\"}]}],\"max_tokens\":4,"
        "\"temperature\":0.0}";
    snprintf(req_buf, sizeof(req_buf),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(ch_body), ch_body);
    resp = http_roundtrip(port, req_buf, &rlen);
    CHECK(strstr(resp, "200 OK") && strstr(resp, "\"object\":\"chat.completion\"") &&
              strstr(resp, "\"role\":\"assistant\""),
          "POST /v1/chat/completions sync");
    free(resp);

    /* 7. POST /v1/chat/completions (SSE stream) */
    const char *chs_body =
        "{\"model\":\"test-gpt2\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
        "\"max_tokens\":4,\"temperature\":0.0,\"stream\":true}";
    snprintf(req_buf, sizeof(req_buf),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(chs_body), chs_body);
    resp = http_roundtrip(port, req_buf, &rlen);
    CHECK(strstr(resp, "200 OK") && strstr(resp, "chat.completion.chunk") &&
              strstr(resp, "\"role\":\"assistant\"") && strstr(resp, "data: [DONE]"),
          "POST /v1/chat/completions stream SSE");
    free(resp);

    /* 8. Invalid JSON -> 400 + method not allowed -> 405 */
    const char *bad_body = "{\"messages\":[]}";
    snprintf(req_buf, sizeof(req_buf),
             "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
             "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
             strlen(bad_body), bad_body);
    resp = http_roundtrip(port, req_buf, &rlen);
    CHECK(strstr(resp, "400 Bad Request") && strstr(resp, "\"error\""), "empty messages -> 400");
    free(resp);

    resp = http_roundtrip(port, "GET /v1/completions HTTP/1.1\r\nHost: localhost\r\n\r\n", &rlen);
    CHECK(strstr(resp, "405 Method Not Allowed") != nullptr, "GET /v1/completions -> 405");
    free(resp);

    /* 9. Context-window exact boundary (`prompt_tokens == max_ctx` succeeds; `max_ctx + 1` -> 400). */
    {
        char p64[65], p65[66];
        memset(p64, '!', 64U); p64[64] = '\0';
        memset(p65, '!', 65U); p65[65] = '\0';
        char b64[256], b65[256];
        snprintf(b64, sizeof(b64),
                 "{\"model\":\"test-gpt2\",\"prompt\":\"%s\",\"max_tokens\":4,\"temperature\":0.0}", p64);
        snprintf(b65, sizeof(b65),
                 "{\"model\":\"test-gpt2\",\"prompt\":\"%s\",\"max_tokens\":4,\"temperature\":0.0}", p65);
        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(b64), b64);
        resp = http_roundtrip(port, req_buf, &rlen);
        CHECK(strstr(resp, "200 OK") && strstr(resp, "\"prompt_tokens\":64") &&
                  strstr(resp, "\"completion_tokens\":1"),
              "prompt_tokens == max_ctx succeeds with 1 sampled token");
        free(resp);

        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(b65), b65);
        resp = http_roundtrip(port, req_buf, &rlen);
        CHECK(strstr(resp, "400 Bad Request") != nullptr, "prompt_tokens > max_ctx -> 400");
        free(resp);
    }

    /* 10. HTTP framing & JSON validation regressions (chunked BWS+ext+trailers, -5 CL, NUL, underflow, stops, multi-prompt). */
    {
        const char *cbody = "{\"prompt\":\"hello\",\"max_tokens\":1,\"temperature\":0.0}";
        size_t clen = strlen(cbody);
        char chunked_req[512];
        snprintf(chunked_req, sizeof(chunked_req),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Transfer-Encoding: chunked\r\n\r\n"
                 "%zx ;ext=very-long-rfc9112-chunk-extension-value-over-32-bytes\r\n%s\r\n"
                 "0 ;final=1\r\nX-Trailer: ok\r\n\r\n",
                 clen, cbody);
        resp = http_roundtrip(port, chunked_req, &rlen);
        CHECK(strstr(resp, "200 OK") && strstr(resp, "\"object\":\"text_completion\""),
              "RFC 9112 chunked with BWS, long extension, and trailer succeeds");
        free(resp);

        resp = http_roundtrip(port,
                              "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                              "Content-Length: -5\r\n\r\n{}",
                              &rlen);
        CHECK(strstr(resp, "400 Bad Request") != nullptr, "negative Content-Length -> 400");
        free(resp);

        const char nul_hdr[] =
            "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Bad: a\0b\r\n\r\n";
        resp = http_roundtrip_len(port, nul_hdr, sizeof(nul_hdr) - 1U, &rlen);
        CHECK(strstr(resp, "400 Bad Request") != nullptr, "embedded NUL in HTTP header -> 400");
        free(resp);

        const char *bad_bodies[] = {
            "{\"prompt\":\"hello\",\"temperature\":1e-50}",
            "{\"prompt\":\"hello\",\"top_p\":1e-50}",
            "{\"prompt\":\"hello\",\"min_p\":1e-50}",
            "{\"prompt\":[\"first\",\"second\"]}",
            "{\"prompt\":\"hello\",\"stop\":[\"a\",\"b\",\"c\",\"d\",\"e\",\"f\",\"g\",\"h\",\"i\"]}",
        };
        for (size_t i = 0U; i < sizeof(bad_bodies) / sizeof(bad_bodies[0]); ++i) {
            snprintf(req_buf, sizeof(req_buf),
                     "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                     "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                     strlen(bad_bodies[i]), bad_bodies[i]);
            resp = http_roundtrip(port, req_buf, &rlen);
            CHECK(strstr(resp, "400 Bad Request") != nullptr,
                  "float underflow / multi-prompt / too-many-stops -> 400");
            free(resp);
        }
    }

    /* 11. Unseeded temperature > 0 must NOT repeat frozen seed; explicit seed MUST repeat. */
    {
        const char *seeded =
            "{\"prompt\":\"hello\",\"max_tokens\":4,\"temperature\":1.5,\"seed\":42}";
        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(seeded), seeded);
        char *r1 = http_roundtrip(port, req_buf, &rlen);
        char *r2 = http_roundtrip(port, req_buf, &rlen);
        const char *t1 = strstr(r1, "\"text\":");
        const char *t2 = strstr(r2, "\"text\":");
        CHECK(t1 && t2 && strncmp(t1, t2, 24U) == 0, "explicit seed repeats deterministically");
        free(r1);
        free(r2);

        const char *unseeded =
            "{\"prompt\":\"hello\",\"max_tokens\":8,\"temperature\":10.0}";
        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(unseeded), unseeded);
        char first_text[64] = {0};
        bool saw_diff = false;
        for (int k = 0; k < 10; ++k) {
            char *rk = http_roundtrip(port, req_buf, &rlen);
            const char *tk = strstr(rk, "\"text\":");
            CHECK(tk != nullptr, "unseeded completion response");
            char cur[64] = {0};
            snprintf(cur, sizeof(cur), "%.40s", tk);
            if (k == 0) {
                snprintf(first_text, sizeof(first_text), "%s", cur);
            } else if (strcmp(first_text, cur) != 0) {
                saw_diff = true;
            }
            free(rk);
        }
        CHECK(saw_diff, "unseeded temperature > 0 produces varied completions across requests");
    }

    /* 12. Open idle client socket must NOT hang velri_oai_server_stop for 30s. */
#if defined(_WIN32)
    SOCKET idle_s = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(idle_s != INVALID_SOCKET, "idle socket");
#else
    int idle_s = socket(AF_INET, SOCK_STREAM, 0);
    CHECK(idle_s >= 0, "idle socket");
#endif
    {
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        CHECK(inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) == 1, "inet_pton idle");
        CHECK(connect(idle_s, (struct sockaddr *)&addr, sizeof(addr)) == 0, "connect idle");
        const char partial[] = "GET /he";
        CHECK(send(idle_s, partial, sizeof(partial) - 1U, 0) > 0, "send partial");
    }

    velri_oai_server_stop(srv);
#if defined(_WIN32)
    closesocket(idle_s);
#else
    close(idle_s);
#endif
    CHECK(atomic_load(&rrec.ok_gen_count) == 18U, "all 18 generation requests succeeded");
    CHECK(atomic_load(&rrec.saw_prefill_speed) == 18U, "all 18 requests reported Prefill tok/s");
    CHECK(atomic_load(&rrec.saw_decode_speed) >= 1U, "requests reported Decode tok/s");
    printf("  [PASS] /health, /v1/models, /v1/completions, /v1/chat/completions, framing, RNG & prompt shutdown\n");

    velri_oai_server_destroy(srv);
    velri_tokenizer_destroy(tok);

    /* 13. Special-token stop sequence + invalid UTF-8 byte sanitization (U+FFFD). */
    {
        /* Untied tiny GPT-2 where lm_head row 13 strongly dominates -> prompt "hello" (id 7)
         * deterministically predicts token 13 on step 0! */
        velri_model_desc umd = md;
        umd.tie_word_embeddings = false;
        velri_model *umodel = nullptr;
        CHECK_RC(velri_model_create_synthetic(ctx, &umd, &umodel), "create untied model");
        for (size_t i = 0U; i < sizeof(wspecs) / sizeof(wspecs[0]); ++i) {
            CHECK_RC(velri_model_bind_weight(umodel, wspecs[i].name, bufs[i],
                                             wspecs[i].n * sizeof(float)),
                     wspecs[i].name);
        }
        float *lm_w = (float *)calloc((size_t)VOCAB * HIDDEN, sizeof(float));
        CHECK(lm_w != nullptr, "alloc lm_w");
        /* Ensure ln_f(x) has positive dot product with row 13 and negative/zero with all others. */
        for (size_t c = 0U; c < HIDDEN; ++c) {
            lm_w[13U * HIDDEN + c] = 10.0f;
            /* Make wte[7] positive in bufs[0]? Just match sign of ln_f output via probe or use
             * all-positive ln_f bias on a tiny bias copy! */
        }
        float ln_f_pos[HIDDEN];
        for (size_t c = 0U; c < HIDDEN; ++c) ln_f_pos[c] = 5.0f;
        CHECK_RC(velri_model_bind_weight(umodel, "transformer.ln_f.bias", ln_f_pos, sizeof(ln_f_pos)),
                 "bind pos ln_f bias");
        CHECK_RC(velri_model_bind_weight(umodel, "lm_head.weight", lm_w,
                                         (size_t)VOCAB * HIDDEN * sizeof(float)),
                 "bind lm_head");
        velri_program *uprog = nullptr;
        velri_program_options upopts = {.max_ctx = MAX_POS, .prefill_chunk_size = 32U};
        CHECK_RC(velri_program_prepare(ctx, umodel, &upopts, &uprog), "prepare untied prog");

        /* 13a. Token 13 is a non-EOS special token `<|user|>` + stop=["<|user|>"] */
        const char *sp_tok_json =
            "{\"model\":{\"type\":\"BPE\",\"vocab\":{"
            "\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello\":7,"
            "\"\\u0120\":8,\"w\":9,\"r\":10,\"d\":11,\"a\":12,\"<|user|>\":13,\"!\":14,"
            "\"<|endoftext|>\":15},\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o\"]},"
            "\"added_tokens\":[{\"id\":15,\"content\":\"<|endoftext|>\",\"special\":true},"
            "{\"id\":13,\"content\":\"<|user|>\",\"special\":true}],"
            "\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"decoder\":{\"type\":\"ByteLevel\"}}";
        velri_tokenizer *sp_tok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(sp_tok_json, strlen(sp_tok_json), &sp_tok, err,
                                                sizeof(err)),
                 "load special-stop tok");
        velri_oai_server *sp_srv = nullptr;
        velri_oai_config sp_cfg = {.host = "127.0.0.1", .port = 0U, .max_concurrent_requests = 1U,
                                   .model_id = "sp-test"};
        CHECK_RC(velri_oai_server_create(uprog, sp_tok, &sp_cfg, &sp_srv, err, sizeof(err)),
                 "create sp_srv");
        CHECK_RC(velri_oai_server_start(sp_srv, err, sizeof(err)), "start sp_srv");
        uint16_t sp_port = velri_oai_server_bound_port(sp_srv);
        const char *sb =
            "{\"prompt\":\"hello\",\"max_tokens\":4,\"temperature\":0.0,\"stop\":[\"<|user|>\"]}";
        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(sb), sb);
        resp = http_roundtrip(sp_port, req_buf, &rlen);
        CHECK(strstr(resp, "200 OK") && strstr(resp, "\"finish_reason\":\"stop\"") &&
                  strstr(resp, "\"text\":\"\"") && strstr(resp, "<|user|>") == nullptr,
              "special-token stop string matches and terminates cleanly without leaking token");
        free(resp);
        velri_oai_server_destroy(sp_srv);
        velri_tokenizer_destroy(sp_tok);

        /* 13b. Token 13 decodes to a raw invalid UTF-8 byte (0xFF -> ByteLevel U+00FF): JSON
         * must sanitize it to U+FFFD (\xEF\xBF\xBD) and never emit raw 0xFF! */
        const char *u_tok_json =
            "{\"model\":{\"type\":\"BPE\",\"vocab\":{"
            "\"h\":0,\"e\":1,\"l\":2,\"o\":3,\"he\":4,\"hel\":5,\"hell\":6,\"hello\":7,"
            "\"\\u0120\":8,\"w\":9,\"r\":10,\"d\":11,\"a\":12,\"\\u00ff\":13,\"!\":14,"
            "\"<|endoftext|>\":15},\"merges\":[\"h e\",\"he l\",\"hel l\",\"hell o\"]},"
            "\"added_tokens\":[{\"id\":15,\"content\":\"<|endoftext|>\",\"special\":true}],"
            "\"pre_tokenizer\":{\"type\":\"ByteLevel\"},\"decoder\":{\"type\":\"ByteLevel\"}}";
        velri_tokenizer *u_tok = nullptr;
        CHECK_RC(velri_tokenizer_load_from_json(u_tok_json, strlen(u_tok_json), &u_tok, err,
                                                sizeof(err)),
                 "load bad-utf8 tok");
        velri_oai_server *u_srv = nullptr;
        CHECK_RC(velri_oai_server_create(uprog, u_tok, &sp_cfg, &u_srv, err, sizeof(err)),
                 "create u_srv");
        CHECK_RC(velri_oai_server_start(u_srv, err, sizeof(err)), "start u_srv");
        uint16_t u_port = velri_oai_server_bound_port(u_srv);
        const char *ub = "{\"prompt\":\"hello\",\"max_tokens\":1,\"temperature\":0.0}";
        snprintf(req_buf, sizeof(req_buf),
                 "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\n"
                 "Content-Type: application/json\r\nContent-Length: %zu\r\n\r\n%s",
                 strlen(ub), ub);
        resp = http_roundtrip(u_port, req_buf, &rlen);
        CHECK(strstr(resp, "200 OK") && memchr(resp, '\xFF', rlen) == nullptr &&
                  strstr(resp, "\xEF\xBF\xBD") != nullptr,
              "invalid UTF-8 byte is replaced with U+FFFD in JSON response");
        free(resp);
        velri_oai_server_destroy(u_srv);
        velri_tokenizer_destroy(u_tok);

        CHECK_RC(velri_program_destroy(uprog), "destroy uprog");
        CHECK_RC(velri_model_destroy(umodel), "destroy umodel");
        free(lm_w);
        printf("  [PASS] special-token stop matching & invalid UTF-8 U+FFFD sanitization\n");
    }

    CHECK_RC(velri_program_destroy(prog), "destroy prog");
    CHECK_RC(velri_model_destroy(model), "destroy model");
    CHECK_RC(velri_ctx_destroy(ctx), "destroy ctx");
    for (int i = 0; i < nb; ++i) free(bufs[i]);

    printf("ALL OAI server & progress checks PASSED.\n");
    return 0;
}
