//
//  CBasaltE5RT.c
//  CBasaltANE
//
//  Espresso e5rt chained multi-stage execution stream with ping-pong hidden buffers and resident
//  MIL `state<>` inout buffers (inspired by Coyote's `mil_infer/src/ane_pipeline.rs`).
//

#include "CBasaltANE.h"

#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

typedef int64_t e5_rc_t;

typedef struct {
    void *handle;
    e5_rc_t (*cfg_create)(void **);
    e5_rc_t (*cfg_set_cache)(void *, const char *);
    e5_rc_t (*comp_create)(void **, void *);
    e5_rc_t (*opts_create)(void **);
    e5_rc_t (*opts_set_mask)(void *, uint64_t);
    e5_rc_t (*opts_set_recomp)(void *, int32_t);
    e5_rc_t (*opts_set_seg)(void *, const char *);
    e5_rc_t (*compile)(void *, const char *, void *, void **);
    e5_rc_t (*lib_retain_fn)(void *, const char *, void **);
    e5_rc_t (*op_opts_create)(void **, void *);
    e5_rc_t (*op_opts_set_name)(void *, const char *);
    e5_rc_t (*op_opts_set_intermed)(void *, int32_t);
    e5_rc_t (*op_create)(void **, void *);
    e5_rc_t (*op_num_inputs)(void *, uint64_t *);
    e5_rc_t (*op_input_names)(void *, uint64_t, const char **);
    e5_rc_t (*op_num_outputs)(void *, uint64_t *);
    e5_rc_t (*op_output_names)(void *, uint64_t, const char **);
    e5_rc_t (*op_num_inouts)(void *, uint64_t *);
    e5_rc_t (*op_inout_names)(void *, uint64_t, const char **);
    e5_rc_t (*op_in_port)(void *, const char *, void **);
    e5_rc_t (*op_out_port)(void *, const char *, void **);
    e5_rc_t (*op_inout_port)(void *, const char *, void **);
    e5_rc_t (*port_tensor_desc)(void *, void **);
    e5_rc_t (*td_size)(void *, uint64_t *);
    e5_rc_t (*td_release)(void **);
    e5_rc_t (*port_bind)(void *, void *);
    e5_rc_t (*buf_alloc)(void **, uint64_t, uint32_t);
    e5_rc_t (*buf_ptr)(void *, void **);
    e5_rc_t (*buf_release)(void **);
    e5_rc_t (*stream_create)(void **);
    e5_rc_t (*stream_encode)(void *, void *);
    e5_rc_t (*stream_exec)(void *);
    e5_rc_t (*stream_release)(void **);
    e5_rc_t (*op_release)(void **);
    const char *(*last_err)(void);
} E5API;

static E5API g_e5;
static pthread_once_t g_e5_once = PTHREAD_ONCE_INIT;
static int32_t g_e5_ready = 0;
static pthread_mutex_t g_e5_lifecycle_lock = PTHREAD_MUTEX_INITIALIZER;

#define LOAD_SYM(field, name)                              \
    do {                                                   \
        g_e5.field = dlsym(h, name);                       \
        if (!g_e5.field) return;                           \
    } while (0)

static void init_e5rt_once(void) {
    void *h = dlopen("/System/Library/PrivateFrameworks/Espresso.framework/Espresso", RTLD_NOW);
    if (!h) return;
    g_e5.handle = h;
    LOAD_SYM(cfg_create, "e5rt_e5_compiler_config_options_create");
    LOAD_SYM(cfg_set_cache, "e5rt_e5_compiler_config_options_set_cache_bundle_location");
    LOAD_SYM(comp_create, "e5rt_e5_compiler_create_with_config");
    LOAD_SYM(opts_create, "e5rt_e5_compiler_options_create");
    LOAD_SYM(opts_set_mask, "e5rt_e5_compiler_options_set_compute_device_types_mask");
    LOAD_SYM(opts_set_recomp, "e5rt_e5_compiler_options_set_force_recompilation");
    LOAD_SYM(opts_set_seg, "e5rt_e5_compiler_options_set_segmenter");
    LOAD_SYM(compile, "e5rt_e5_compiler_compile");
    LOAD_SYM(lib_retain_fn, "e5rt_program_library_retain_program_function");
    LOAD_SYM(op_opts_create, "e5rt_precompiled_compute_op_create_options_create_with_program_function");
    LOAD_SYM(op_opts_set_name, "e5rt_precompiled_compute_op_create_options_set_operation_name");
    LOAD_SYM(op_opts_set_intermed,
             "e5rt_precompiled_compute_op_create_options_set_allocate_intermediate_buffers");
    LOAD_SYM(op_create,
             "e5rt_execution_stream_operation_create_precompiled_compute_operation_with_options");
    LOAD_SYM(op_num_inputs, "e5rt_execution_stream_operation_get_num_inputs");
    LOAD_SYM(op_input_names, "e5rt_execution_stream_operation_get_input_names");
    LOAD_SYM(op_num_outputs, "e5rt_execution_stream_operation_get_num_outputs");
    LOAD_SYM(op_output_names, "e5rt_execution_stream_operation_get_output_names");
    LOAD_SYM(op_num_inouts, "e5rt_execution_stream_operation_get_num_inouts");
    LOAD_SYM(op_inout_names, "e5rt_execution_stream_operation_get_inout_names");
    LOAD_SYM(op_in_port, "e5rt_execution_stream_operation_retain_input_port");
    LOAD_SYM(op_out_port, "e5rt_execution_stream_operation_retain_output_port");
    LOAD_SYM(op_inout_port, "e5rt_execution_stream_operation_retain_inout_port");
    LOAD_SYM(port_tensor_desc, "e5rt_io_port_retain_tensor_desc");
    LOAD_SYM(td_size, "e5rt_tensor_desc_get_size");
    LOAD_SYM(td_release, "e5rt_tensor_desc_release");
    LOAD_SYM(port_bind, "e5rt_io_port_bind_buffer_object");
    LOAD_SYM(buf_alloc, "e5rt_buffer_object_alloc");
    LOAD_SYM(buf_ptr, "e5rt_buffer_object_get_data_ptr");
    LOAD_SYM(stream_create, "e5rt_execution_stream_create");
    LOAD_SYM(stream_encode, "e5rt_execution_stream_encode_operation");
    LOAD_SYM(stream_exec, "e5rt_execution_stream_execute_sync");
    // Optional release/error helpers
    g_e5.buf_release = dlsym(h, "e5rt_buffer_object_release");
    g_e5.stream_release = dlsym(h, "e5rt_execution_stream_release");
    g_e5.op_release = dlsym(h, "e5rt_execution_stream_operation_release");
    g_e5.last_err = dlsym(h, "e5rt_get_last_error_message");
    g_e5_ready = 1;
}

int32_t basalt_e5rt_probe(void) {
    pthread_once(&g_e5_once, init_e5rt_once);
    return g_e5_ready ? 0 : 1;
}

static void write_err(char *buf, size_t cap, const char *ctx, e5_rc_t rc) {
    if (!buf || cap == 0) return;
    const char *detail = g_e5.last_err ? g_e5.last_err() : NULL;
    if (detail && detail[0]) {
        snprintf(buf, cap, "%s (rc=%lld): %s", ctx, (long long)rc, detail);
    } else {
        snprintf(buf, cap, "%s (rc=%lld)", ctx, (long long)rc);
    }
}

typedef struct {
    char *name;
    void *buf;
    void *ptr;
    size_t bytes;
} NamedBuffer;

struct BasaltE5Pipeline {
    void *stream;
    void **ops;
    int32_t op_count;
    NamedBuffer hidden[2];
    int32_t final_hidden_slot;
    NamedBuffer *shared_inputs;
    int32_t shared_count;
    int32_t shared_cap;
    NamedBuffer *states;
    int32_t state_count;
    int32_t state_cap;
    void **owned_bufs;
    int32_t owned_count;
    int32_t owned_cap;
    char *temp_root;
};

static int track_owned_buf(BasaltE5Pipeline *p, void *buf) {
    if (p->owned_count == p->owned_cap) {
        int32_t ncap = p->owned_cap ? p->owned_cap * 2 : 16;
        void **nb = (void **)realloc(p->owned_bufs, (size_t)ncap * sizeof(void *));
        if (!nb) return -1;
        p->owned_bufs = nb;
        p->owned_cap = ncap;
    }
    p->owned_bufs[p->owned_count++] = buf;
    return 0;
}

static int alloc_e5_buffer(BasaltE5Pipeline *p, size_t bytes, void **out_buf, void **out_ptr) {
    void *buf = NULL;
    if (g_e5.buf_alloc(&buf, (uint64_t)bytes, 0) != 0 || !buf) return -1;
    void *ptr = NULL;
    if (g_e5.buf_ptr(buf, &ptr) != 0 || !ptr) {
        if (g_e5.buf_release) g_e5.buf_release(&buf);
        return -1;
    }
    memset(ptr, 0, bytes);
    if (track_owned_buf(p, buf) != 0) return -1;
    *out_buf = buf;
    *out_ptr = ptr;
    return 0;
}

static size_t port_byte_size(void *port) {
    void *td = NULL;
    if (g_e5.port_tensor_desc(port, &td) != 0 || !td) return 0;
    uint64_t bytes = 0;
    g_e5.td_size(td, &bytes);
    g_e5.td_release(&td);
    return (size_t)bytes;
}

static NamedBuffer *find_named(NamedBuffer *arr, int32_t count, const char *name) {
    for (int32_t i = 0; i < count; i++) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

static NamedBuffer *append_named(NamedBuffer **arr, int32_t *count, int32_t *cap,
                                 const char *name, void *buf, void *ptr, size_t bytes) {
    if (*count == *cap) {
        int32_t ncap = *cap ? *cap * 2 : 16;
        NamedBuffer *na = (NamedBuffer *)realloc(*arr, (size_t)ncap * sizeof(NamedBuffer));
        if (!na) return NULL;
        *arr = na;
        *cap = ncap;
    }
    NamedBuffer *slot = &(*arr)[(*count)++];
    slot->name = strdup(name);
    slot->buf = buf;
    slot->ptr = ptr;
    slot->bytes = bytes;
    return slot;
}

static int write_file_all(const char *path, const void *data, size_t len) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)data;
    size_t off = 0;
    while (off < len) {
        ssize_t w = write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return -1;
        }
        off += (size_t)w;
    }
    close(fd);
    return 0;
}

static void basalt_e5rt_pipeline_destroy_locked(BasaltE5Pipeline *pipe);

static int mkdir_p(const char *path, mode_t mode) {
    char tmp[1024];
    size_t len = strlen(path);
    if (len == 0 || len >= sizeof tmp) return -1;
    memcpy(tmp, path, len + 1);
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, mode) != 0 && errno != EEXIST) return -1;
    return 0;
}

static void resolve_persistent_e5_base(char *out, size_t cap) {
    const char *home = getenv("HOME");
    if (home && home[0] == '/') {
        snprintf(out, cap, "%s/.cache/basalt/ane-e5", home);
        if (mkdir_p(out, 0700) == 0) return;
    }
    const char *tmpdir = getenv("TMPDIR");
    if (tmpdir && tmpdir[0] == '/') {
        size_t tlen = strlen(tmpdir);
        while (tlen > 1 && tmpdir[tlen - 1] == '/') tlen--;
        snprintf(out, cap, "%.*s/basalt-ane-e5", (int)tlen, tmpdir);
        if (mkdir_p(out, 0700) == 0) return;
    }
    snprintf(out, cap, "/tmp/basalt-ane-e5");
    mkdir_p(out, 0700);
}

static void compute_pipeline_cache_key(
    int32_t stage_count,
    const uint8_t *mil_bytes,
    const size_t *mil_offsets,
    const size_t *mil_lengths,
    const uint8_t *weight_bytes,
    const size_t *weight_offsets,
    const size_t *weight_lengths,
    uint64_t device_mask,
    char hex_out[65]
) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    char osver[64] = {0};
    size_t osver_len = sizeof(osver) - 1;
    if (sysctlbyname("kern.osversion", osver, &osver_len, NULL, 0) == 0) {
        CC_SHA256_Update(&ctx, osver, (CC_LONG)strlen(osver));
    }
    int32_t arch = basalt_ane_hwx_host_arch();
    CC_SHA256_Update(&ctx, &arch, (CC_LONG)sizeof(arch));
    CC_SHA256_Update(&ctx, &device_mask, (CC_LONG)sizeof(device_mask));
    CC_SHA256_Update(&ctx, &stage_count, (CC_LONG)sizeof(stage_count));
    for (int32_t s = 0; s < stage_count; s++) {
        uint64_t ml = (uint64_t)mil_lengths[s];
        CC_SHA256_Update(&ctx, &ml, (CC_LONG)sizeof(ml));
        if (ml > 0) {
            CC_SHA256_Update(&ctx, mil_bytes + mil_offsets[s], (CC_LONG)mil_lengths[s]);
        }
        uint64_t wl = (weight_bytes && weight_offsets && weight_lengths) ? (uint64_t)weight_lengths[s] : 0;
        CC_SHA256_Update(&ctx, &wl, (CC_LONG)sizeof(wl));
        if (wl > 0) {
            // Hash full blob when <= 16 MiB, else first/middle/last 1 MiB slices + exact byte length.
            const uint8_t *wptr = weight_bytes + weight_offsets[s];
            if (wl <= (16ULL << 20)) {
                CC_SHA256_Update(&ctx, wptr, (CC_LONG)wl);
            } else {
                const size_t slice = 1U << 20;
                CC_SHA256_Update(&ctx, wptr, (CC_LONG)slice);
                CC_SHA256_Update(&ctx, wptr + (wl / 2) - (slice / 2), (CC_LONG)slice);
                CC_SHA256_Update(&ctx, wptr + (wl - slice), (CC_LONG)slice);
            }
        }
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static const char hex[] = "0123456789abcdef";
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; i++) {
        hex_out[i * 2] = hex[digest[i] >> 4];
        hex_out[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    hex_out[64] = '\0';
}

static int file_has_size(const char *path, size_t expected_len) {
    struct stat st;
    if (lstat(path, &st) != 0) return 0;
    return S_ISREG(st.st_mode) && (size_t)st.st_size == expected_len;
}

static BasaltE5Pipeline *basalt_e5rt_pipeline_create_locked(
    int32_t stage_count,
    const uint8_t *mil_bytes,
    const size_t *mil_offsets,
    const size_t *mil_lengths,
    const uint8_t *weight_bytes,
    const size_t *weight_offsets,
    const size_t *weight_lengths,
    uint64_t device_mask,
    char *error,
    size_t error_capacity
) {
    if (basalt_e5rt_probe() != 0) {
        write_err(error, error_capacity, "e5rt unavailable", 1);
        return NULL;
    }
    if (stage_count <= 0 || !mil_bytes || !mil_offsets || !mil_lengths) {
        write_err(error, error_capacity, "invalid arguments", 1);
        return NULL;
    }

    BasaltE5Pipeline *pipe = (BasaltE5Pipeline *)calloc(1, sizeof(BasaltE5Pipeline));
    if (!pipe) return NULL;
    pipe->ops = (void **)calloc((size_t)stage_count, sizeof(void *));
    if (!pipe->ops) { free(pipe); return NULL; }

    // Route E5 compiled bundles into a deterministic content-addressed persistent cache directory
    // (`~/.cache/basalt/ane-e5/<sha256>` with TMPDIR fallback) and keep `force_recompilation = 0`
    // so warm launches reuse cached E5 bundles instead of leaking unlinked `.bc.mlir` files in ANECompilerService.
    char cache_base[512];
    resolve_persistent_e5_base(cache_base, sizeof cache_base);
    char key_hex[65];
    compute_pipeline_cache_key(
        stage_count, mil_bytes, mil_offsets, mil_lengths,
        weight_bytes, weight_offsets, weight_lengths, device_mask, key_hex);
    char root[768];
    snprintf(root, sizeof root, "%s/%s", cache_base, key_hex);
    if (mkdir_p(root, 0700) != 0) {
        write_err(error, error_capacity, "e5rt persistent cache mkdir failed", errno);
        basalt_e5rt_pipeline_destroy_locked(pipe);
        return NULL;
    }
    pipe->temp_root = strdup(root);

    char cache_dir[896];
    snprintf(cache_dir, sizeof cache_dir, "%s/cache", root);
    mkdir(cache_dir, 0700);

    void *cfg = NULL, *comp = NULL, *opts = NULL;
    e5_rc_t rc = 0;
    if ((rc = g_e5.cfg_create(&cfg)) != 0 ||
        (rc = g_e5.cfg_set_cache(cfg, cache_dir)) != 0 ||
        (rc = g_e5.comp_create(&comp, cfg)) != 0 ||
        (rc = g_e5.opts_create(&opts)) != 0 ||
        (rc = g_e5.opts_set_mask(opts, device_mask)) != 0 ||
        (rc = g_e5.opts_set_recomp(opts, 0)) != 0 ||
        (rc = g_e5.opts_set_seg(opts, "graph")) != 0) {
        write_err(error, error_capacity, "e5rt compiler setup", rc);
        basalt_e5rt_pipeline_destroy_locked(pipe);
        return NULL;
    }

    if ((rc = g_e5.stream_create(&pipe->stream)) != 0) {
        write_err(error, error_capacity, "stream_create", rc);
        basalt_e5rt_pipeline_destroy_locked(pipe);
        return NULL;
    }

    for (int32_t s = 0; s < stage_count; s++) {
        char stage_dir[896], weights_dir[960], mil_path[960], blob_path[960];
        snprintf(stage_dir, sizeof stage_dir, "%s/s%d", root, s);
        mkdir(stage_dir, 0700);
        if (weight_bytes && weight_offsets && weight_lengths && weight_lengths[s] > 0) {
            snprintf(weights_dir, sizeof weights_dir, "%s/weights", stage_dir);
            mkdir(weights_dir, 0700);
            snprintf(blob_path, sizeof blob_path, "%s/weight.bin", weights_dir);
            if (!file_has_size(blob_path, weight_lengths[s])) {
                if (write_file_all(blob_path, weight_bytes + weight_offsets[s], weight_lengths[s]) != 0) {
                    write_err(error, error_capacity, "write weight.bin", errno);
                    basalt_e5rt_pipeline_destroy_locked(pipe);
                    return NULL;
                }
            }
        }
        snprintf(mil_path, sizeof mil_path, "%s/model.mil", stage_dir);
        if (!file_has_size(mil_path, mil_lengths[s])) {
            if (write_file_all(mil_path, mil_bytes + mil_offsets[s], mil_lengths[s]) != 0) {
                write_err(error, error_capacity, "write model.mil", errno);
                basalt_e5rt_pipeline_destroy_locked(pipe);
                return NULL;
            }
        }

        void *lib = NULL, *fn = NULL, *oo = NULL, *op = NULL;
        if ((rc = g_e5.compile(comp, mil_path, opts, &lib)) != 0 || !lib) {
            write_err(error, error_capacity, "e5_compiler_compile", rc);
            basalt_e5rt_pipeline_destroy_locked(pipe);
            return NULL;
        }
        char op_name[32];
        snprintf(op_name, sizeof op_name, "stage_%d", s);
        if ((rc = g_e5.lib_retain_fn(lib, "main", &fn)) != 0 ||
            (rc = g_e5.op_opts_create(&oo, fn)) != 0 ||
            (rc = g_e5.op_opts_set_name(oo, op_name)) != 0 ||
            (rc = g_e5.op_opts_set_intermed(oo, 1)) != 0 ||
            (rc = g_e5.op_create(&op, oo)) != 0 || !op) {
            write_err(error, error_capacity, "op_create", rc);
            basalt_e5rt_pipeline_destroy_locked(pipe);
            return NULL;
        }
        pipe->ops[pipe->op_count++] = op;

        // Ping-pong hidden buffers: stage s reads hidden[s % 2] on "x", writes hidden[(s+1) % 2] on "out".
        int32_t in_slot = s & 1;
        int32_t out_slot = (s + 1) & 1;

        uint64_t nin = 0;
        if (g_e5.op_num_inputs(op, &nin) == 0 && nin > 0) {
            const char **names = (const char **)calloc((size_t)nin, sizeof(const char *));
            g_e5.op_input_names(op, nin, names);
            for (uint64_t i = 0; i < nin; i++) {
                const char *nm = names[i];
                if (!nm) continue;
                void *port = NULL;
                if ((rc = g_e5.op_in_port(op, nm, &port)) != 0) {
                    free(names);
                    write_err(error, error_capacity, "retain_input_port", rc);
                    basalt_e5rt_pipeline_destroy_locked(pipe);
                    return NULL;
                }
                size_t bytes = port_byte_size(port);
                if (strcmp(nm, "x") == 0) {
                    if (!pipe->hidden[in_slot].buf) {
                        void *b = NULL, *ptr = NULL;
                        if (alloc_e5_buffer(pipe, bytes, &b, &ptr) != 0) {
                            free(names);
                            write_err(error, error_capacity, "alloc hidden input", 1);
                            basalt_e5rt_pipeline_destroy_locked(pipe);
                            return NULL;
                        }
                        pipe->hidden[in_slot].name = strdup("x");
                        pipe->hidden[in_slot].buf = b;
                        pipe->hidden[in_slot].ptr = ptr;
                        pipe->hidden[in_slot].bytes = bytes;
                    }
                    if ((rc = g_e5.port_bind(port, pipe->hidden[in_slot].buf)) != 0) {
                        free(names);
                        write_err(error, error_capacity, "bind hidden input", rc);
                        basalt_e5rt_pipeline_destroy_locked(pipe);
                        return NULL;
                    }
                } else {
                    NamedBuffer *existing = find_named(pipe->shared_inputs, pipe->shared_count, nm);
                    void *target_buf = NULL;
                    if (existing && existing->bytes == bytes) {
                        target_buf = existing->buf;
                    } else {
                        void *b = NULL, *ptr = NULL;
                        if (alloc_e5_buffer(pipe, bytes, &b, &ptr) != 0) {
                            free(names);
                            write_err(error, error_capacity, "alloc shared input", 1);
                            basalt_e5rt_pipeline_destroy_locked(pipe);
                            return NULL;
                        }
                        append_named(&pipe->shared_inputs, &pipe->shared_count, &pipe->shared_cap,
                                     nm, b, ptr, bytes);
                        target_buf = b;
                    }
                    if ((rc = g_e5.port_bind(port, target_buf)) != 0) {
                        free(names);
                        write_err(error, error_capacity, "bind shared input", rc);
                        basalt_e5rt_pipeline_destroy_locked(pipe);
                        return NULL;
                    }
                }
            }
            free(names);
        }

        uint64_t nout = 0;
        if (g_e5.op_num_outputs(op, &nout) == 0 && nout > 0) {
            const char **names = (const char **)calloc((size_t)nout, sizeof(const char *));
            g_e5.op_output_names(op, nout, names);
            for (uint64_t i = 0; i < nout; i++) {
                const char *nm = names[i];
                if (!nm) continue;
                void *port = NULL;
                if ((rc = g_e5.op_out_port(op, nm, &port)) != 0) {
                    free(names);
                    write_err(error, error_capacity, "retain_output_port", rc);
                    basalt_e5rt_pipeline_destroy_locked(pipe);
                    return NULL;
                }
                size_t bytes = port_byte_size(port);
                if (strcmp(nm, "out") == 0) {
                    if (!pipe->hidden[out_slot].buf) {
                        void *b = NULL, *ptr = NULL;
                        if (alloc_e5_buffer(pipe, bytes, &b, &ptr) != 0) {
                            free(names);
                            write_err(error, error_capacity, "alloc hidden output", 1);
                            basalt_e5rt_pipeline_destroy_locked(pipe);
                            return NULL;
                        }
                        pipe->hidden[out_slot].name = strdup("out");
                        pipe->hidden[out_slot].buf = b;
                        pipe->hidden[out_slot].ptr = ptr;
                        pipe->hidden[out_slot].bytes = bytes;
                    }
                    if ((rc = g_e5.port_bind(port, pipe->hidden[out_slot].buf)) != 0) {
                        free(names);
                        write_err(error, error_capacity, "bind hidden output", rc);
                        basalt_e5rt_pipeline_destroy_locked(pipe);
                        return NULL;
                    }
                    pipe->final_hidden_slot = out_slot;
                } else {
                    void *b = NULL, *ptr = NULL;
                    if (alloc_e5_buffer(pipe, bytes, &b, &ptr) != 0 ||
                        (rc = g_e5.port_bind(port, b)) != 0) {
                        free(names);
                        write_err(error, error_capacity, "bind aux output", rc);
                        basalt_e5rt_pipeline_destroy_locked(pipe);
                        return NULL;
                    }
                }
            }
            free(names);
        }

        uint64_t nio = 0;
        if (g_e5.op_num_inouts(op, &nio) == 0 && nio > 0) {
            const char **names = (const char **)calloc((size_t)nio, sizeof(const char *));
            g_e5.op_inout_names(op, nio, names);
            for (uint64_t i = 0; i < nio; i++) {
                const char *nm = names[i];
                if (!nm) continue;
                void *port = NULL;
                if ((rc = g_e5.op_inout_port(op, nm, &port)) != 0) {
                    free(names);
                    write_err(error, error_capacity, "retain_inout_port", rc);
                    basalt_e5rt_pipeline_destroy_locked(pipe);
                    return NULL;
                }
                size_t bytes = port_byte_size(port);
                void *b = NULL, *ptr = NULL;
                if (alloc_e5_buffer(pipe, bytes, &b, &ptr) != 0 ||
                    (rc = g_e5.port_bind(port, b)) != 0) {
                    free(names);
                    write_err(error, error_capacity, "bind state port", rc);
                    basalt_e5rt_pipeline_destroy_locked(pipe);
                    return NULL;
                }
                append_named(&pipe->states, &pipe->state_count, &pipe->state_cap, nm, b, ptr, bytes);
            }
            free(names);
        }

        if ((rc = g_e5.stream_encode(pipe->stream, op)) != 0) {
            write_err(error, error_capacity, "stream_encode", rc);
            basalt_e5rt_pipeline_destroy_locked(pipe);
            return NULL;
        }
    }

    return pipe;
}

BasaltE5Pipeline *basalt_e5rt_pipeline_create(
    int32_t stage_count,
    const uint8_t *mil_bytes,
    const size_t *mil_offsets,
    const size_t *mil_lengths,
    const uint8_t *weight_bytes,
    const size_t *weight_offsets,
    const size_t *weight_lengths,
    uint64_t device_mask,
    char *error,
    size_t error_capacity
) {
    pthread_mutex_lock(&g_e5_lifecycle_lock);
    BasaltE5Pipeline *res = basalt_e5rt_pipeline_create_locked(
        stage_count, mil_bytes, mil_offsets, mil_lengths,
        weight_bytes, weight_offsets, weight_lengths,
        device_mask, error, error_capacity);
    pthread_mutex_unlock(&g_e5_lifecycle_lock);
    return res;
}

static void basalt_e5rt_pipeline_destroy_locked(BasaltE5Pipeline *pipe) {
    if (!pipe) return;
    if (pipe->stream && g_e5.stream_release) g_e5.stream_release(&pipe->stream);
    for (int32_t i = 0; i < pipe->op_count; i++) {
        if (pipe->ops[i] && g_e5.op_release) g_e5.op_release(&pipe->ops[i]);
    }
    free(pipe->ops);
    for (int32_t i = 0; i < pipe->owned_count; i++) {
        if (pipe->owned_bufs[i] && g_e5.buf_release) g_e5.buf_release(&pipe->owned_bufs[i]);
    }
    free(pipe->owned_bufs);
    for (int i = 0; i < 2; i++) free(pipe->hidden[i].name);
    for (int32_t i = 0; i < pipe->shared_count; i++) free(pipe->shared_inputs[i].name);
    free(pipe->shared_inputs);
    for (int32_t i = 0; i < pipe->state_count; i++) free(pipe->states[i].name);
    free(pipe->states);
    if (pipe->temp_root) {
        // Best-effort cleanup of temp_root via nftw/rm would require extra headers; keep it clean & small.
        free(pipe->temp_root);
    }
    free(pipe);
}

void basalt_e5rt_pipeline_destroy(BasaltE5Pipeline *pipe) {
    if (!pipe) return;
    pthread_mutex_lock(&g_e5_lifecycle_lock);
    basalt_e5rt_pipeline_destroy_locked(pipe);
    pthread_mutex_unlock(&g_e5_lifecycle_lock);
}

int32_t basalt_e5rt_pipeline_write_input(
    BasaltE5Pipeline *pipe, const char *name, const void *source, size_t byte_count
) {
    if (!pipe || !name || !source) return 1;
    if (strcmp(name, "x") == 0) {
        if (!pipe->hidden[0].ptr || byte_count != pipe->hidden[0].bytes) return 2;
        memcpy(pipe->hidden[0].ptr, source, byte_count);
        return 0;
    }
    NamedBuffer *slot = find_named(pipe->shared_inputs, pipe->shared_count, name);
    if (!slot || !slot->ptr || byte_count != slot->bytes) return 2;
    memcpy(slot->ptr, source, byte_count);
    return 0;
}

int32_t basalt_e5rt_pipeline_read_output(
    const BasaltE5Pipeline *pipe, void *destination, size_t byte_count
) {
    if (!pipe || !destination) return 1;
    const NamedBuffer *slot = &pipe->hidden[pipe->final_hidden_slot];
    if (!slot->ptr || byte_count != slot->bytes) return 2;
    memcpy(destination, slot->ptr, byte_count);
    return 0;
}

int32_t basalt_e5rt_pipeline_zero_states(BasaltE5Pipeline *pipe) {
    if (!pipe) return 1;
    for (int32_t i = 0; i < pipe->state_count; i++) {
        if (pipe->states[i].ptr && pipe->states[i].bytes > 0) {
            memset(pipe->states[i].ptr, 0, pipe->states[i].bytes);
        }
    }
    return 0;
}

int32_t basalt_e5rt_pipeline_write_state(
    BasaltE5Pipeline *pipe, const char *name, const void *source, size_t byte_count
) {
    if (!pipe || !name || !source) return 1;
    NamedBuffer *slot = find_named(pipe->states, pipe->state_count, name);
    if (!slot || !slot->ptr || byte_count != slot->bytes) return 2;
    memcpy(slot->ptr, source, byte_count);
    return 0;
}

int32_t basalt_e5rt_pipeline_read_state(
    const BasaltE5Pipeline *pipe, const char *name, void *destination, size_t byte_count
) {
    if (!pipe || !name || !destination) return 1;
    NamedBuffer *slot = find_named(pipe->states, pipe->state_count, name);
    if (!slot || !slot->ptr || byte_count != slot->bytes) return 2;
    memcpy(destination, slot->ptr, byte_count);
    return 0;
}

int32_t basalt_e5rt_pipeline_execute(
    BasaltE5Pipeline *pipe, char *error, size_t error_capacity
) {
    if (!pipe || !pipe->stream) return 1;
    e5_rc_t rc = g_e5.stream_exec(pipe->stream);
    if (rc != 0) {
        write_err(error, error_capacity, "stream_execute_sync", rc);
        return 2;
    }
    return 0;
}

int32_t basalt_e5rt_pipeline_state_count(const BasaltE5Pipeline *pipe) {
    return pipe ? pipe->state_count : 0;
}
