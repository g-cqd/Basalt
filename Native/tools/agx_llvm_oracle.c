/*
 * agx_llvm_oracle.c — Optional developer-only AGX2 / AGX3 MCDisassembler & TableGen metadata oracle.
 *
 * Cross-checks Basalt's AGX2 (M1/M2) and AGX3 (M3/M4/M5) encoders and decoders against Apple's
 * live GPUCompiler.framework libLLVM.dylib across macOS updates.
 *
 * Technique (discovered by AGXForge):
 *   libLLVM exports LLVMInitializeAGX{2,3}{TargetInfo,TargetMC,Disassembler}, populates
 *   llvm::Target's MCDisassemblerCtorFn slot (+0x80 / index 16), and leaves only
 *   MCInstPrinterCtorFn (+0x88 / index 17) NULL. Installing a minimal capture printer at slot 17
 *   records the decoded instruction byte length, numeric opcode ID, and typed MCOperand list
 *   directly from Apple's own decoder.
 *
 * Build (developer-only, never linked into production Basalt targets):
 *   clang -O2 -Wall -Wextra -o /tmp/agx_llvm_oracle Native/tools/agx_llvm_oracle.c
 *
 * Usage:
 *   agx_llvm_oracle probe                          # check AGX2 & AGX3 availability + TableGen counts
 *   agx_llvm_oracle dis <agx2|agx3> <cpu> <hex>    # decode hex byte stream (e.g. agx2 g14s 2a81c0820300)
 *   agx_llvm_oracle dis-file <agx2|agx3> <cpu> <path> [offset] [length]
 *   agx_llvm_oracle verify-tsv <agx2|agx3> <cpu> <words.tsv>
 *   agx_llvm_oracle meta <agx2|agx3> <summary|classes|regs>
 */

#include <ctype.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LIBLLVM_DEFAULT \
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/libLLVM.dylib"

#define TARGET_MCINSTRINFO_CTOR    8
#define TARGET_MCREGINFO_CTOR      10
#define TARGET_MCDISASSEMBLER_CTOR 16
#define TARGET_MCINSTPRINTER_CTOR  17

#define MCINST_OPS_PTR    0x10
#define MCINST_OPS_SIZE   0x18
#define MCOPERAND_STRIDE  16
#define MCOPERAND_VALUE   8
#define MAX_OPERANDS      64

#define INSTRDESC_STRIDE  48
#define REGCLASS_STRIDE   32

typedef void   (*VoidFn)(void);
typedef int    (*GetTargetFromTriple)(const char *, void **, char **);
typedef void  *(*CreateDisasmCPU)(const char *, const char *, void *, int, void *, void *);
typedef void   (*DisasmDispose)(void *);
typedef size_t (*DisasmInstruction)(void *, uint8_t *, uint64_t, uint64_t, char *, size_t);
typedef void  *(*Ctor0)(void);
typedef void  *(*Ctor1)(void *);
typedef void  *(*TripleCtor)(void *, const void *);

static unsigned g_opcode = 0;
static unsigned g_count = 0;
static uint8_t  g_kind[MAX_OPERANDS];
static int64_t  g_value[MAX_OPERANDS];
static int      g_captured = 0;

static long stub_vfn(void *a, void *b, void *c, void *d, void *e, void *f) {
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
    return 0;
}

static long capture_print_inst(void *self, const void *mi, uint64_t addr,
                               void *annot, void *sti, void *os) {
    (void)self; (void)addr; (void)annot; (void)sti; (void)os;
    const uint8_t *inst = (const uint8_t *)mi;
    g_opcode = *(const unsigned *)inst;
    g_count  = *(const unsigned *)(inst + MCINST_OPS_SIZE);
    const uint8_t *ops = *(const uint8_t *const *)(inst + MCINST_OPS_PTR);
    if (!ops || g_count > MAX_OPERANDS) {
        g_count = 0;
        g_captured = ops ? -1 : 0;
        return 0;
    }
    for (unsigned k = 0; k < g_count; k++) {
        const uint8_t *op = ops + MCOPERAND_STRIDE * k;
        g_kind[k]  = op[0];
        g_value[k] = *(const int64_t *)(op + MCOPERAND_VALUE);
    }
    g_captured = 1;
    return 0;
}

static void *g_printer_vtable[32];

static void *printer_factory(void *a, void *b, void *c, void *d, void *e) {
    (void)a; (void)b; (void)c; (void)d; (void)e;
    void **obj = (void **)calloc(1, 1024);
    if (obj) obj[0] = g_printer_vtable;
    return obj;
}

static void *open_libllvm(void) {
    for (int i = 0; i < 32; i++) g_printer_vtable[i] = (void *)stub_vfn;
    g_printer_vtable[4] = (void *)capture_print_inst;

    const char *env_path = getenv("BASALT_AGX_LIBLLVM");
    const char *path = (env_path && env_path[0]) ? env_path : LIBLLVM_DEFAULT;
    void *lib = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!lib) {
        fprintf(stderr, "agx_llvm_oracle: dlopen(%s) failed: %s\n", path, dlerror());
        return NULL;
    }
    return lib;
}

static int init_arch(void *lib, const char *arch, const char **out_triple) {
    const char *tag = NULL;
    if (strcmp(arch, "agx2") == 0) {
        tag = "AGX2";
        *out_triple = "agx2-apple-macos";
    } else if (strcmp(arch, "agx3") == 0) {
        tag = "AGX3";
        *out_triple = "agx3-apple-macos";
    } else {
        fprintf(stderr, "agx_llvm_oracle: unknown arch '%s' (expected agx2 or agx3)\n", arch);
        return -1;
    }
    const char *suffixes[3] = { "TargetInfo", "TargetMC", "Disassembler" };
    for (int i = 0; i < 3; i++) {
        char sym[128];
        snprintf(sym, sizeof sym, "LLVMInitialize%s%s", tag, suffixes[i]);
        VoidFn fn = (VoidFn)dlsym(lib, sym);
        if (!fn) {
            fprintf(stderr, "agx_llvm_oracle: missing symbol %s\n", sym);
            return -1;
        }
        fn();
    }
    return 0;
}

static void *create_disassembler(void *lib, const char *arch, const char *cpu) {
    const char *triple = NULL;
    if (init_arch(lib, arch, &triple) != 0) return NULL;
    GetTargetFromTriple get_target = (GetTargetFromTriple)dlsym(lib, "LLVMGetTargetFromTriple");
    CreateDisasmCPU create_dis = (CreateDisasmCPU)dlsym(lib, "LLVMCreateDisasmCPU");
    if (!get_target || !create_dis) {
        fprintf(stderr, "agx_llvm_oracle: missing LLVM target/disasm exports\n");
        return NULL;
    }
    void *target = NULL;
    char *err = NULL;
    if (get_target(triple, &target, &err) != 0 || !target) {
        fprintf(stderr, "agx_llvm_oracle: LLVMGetTargetFromTriple(%s) failed: %s\n",
                triple, err ? err : "unknown");
        return NULL;
    }
    void **slots = (void **)target;
    if (!slots[TARGET_MCDISASSEMBLER_CTOR]) {
        fprintf(stderr, "agx_llvm_oracle: MCDisassembler ctor slot is NULL for %s\n", triple);
        return NULL;
    }
    slots[TARGET_MCINSTPRINTER_CTOR] = (void *)printer_factory;
    void *dc = create_dis(triple, cpu, NULL, 0, NULL, NULL);
    if (!dc) {
        fprintf(stderr, "agx_llvm_oracle: LLVMCreateDisasmCPU(%s, %s) returned NULL\n", triple, cpu);
    }
    return dc;
}

static const char *kind_label(uint8_t k) {
    switch (k) {
        case 1: return "reg";
        case 2: return "imm";
        case 3: return "sfp";
        case 4: return "dfp";
        case 5: return "expr";
        case 6: return "inst";
        default: return "unk";
    }
}

static int parse_hex(const char *hex, uint8_t **out_buf, size_t *out_len) {
    size_t n = strlen(hex);
    uint8_t *buf = (uint8_t *)malloc(n / 2 + 1);
    if (!buf) return -1;
    size_t len = 0;
    int hi = -1;
    for (size_t i = 0; i < n; i++) {
        char c = hex[i];
        if (isspace((unsigned char)c) || c == '_' || c == ':') continue;
        int v = (c >= '0' && c <= '9') ? (c - '0')
              : (c >= 'a' && c <= 'f') ? (c - 'a' + 10)
              : (c >= 'A' && c <= 'F') ? (c - 'A' + 10) : -1;
        if (v < 0) { free(buf); return -1; }
        if (hi < 0) hi = v;
        else { buf[len++] = (uint8_t)((hi << 4) | v); hi = -1; }
    }
    if (hi >= 0) { free(buf); return -1; }
    *out_buf = buf;
    *out_len = len;
    return 0;
}

static void decode_stream(void *lib, void *dc, uint8_t *buf, size_t len, uint64_t base_pc) {
    DisasmInstruction dis = (DisasmInstruction)dlsym(lib, "LLVMDisasmInstruction");
    char scratch[256];
    size_t off = 0;
    while (off < len) {
        g_captured = 0;
        g_opcode = 0;
        g_count = 0;
        size_t sz = dis(dc, buf + off, len - off, base_pc + off, scratch, sizeof scratch);
        if (sz == 0) {
            printf("0x%04zx\t0\tINVALID\t%02x%02x\n",
                   off, buf[off], (off + 1 < len) ? buf[off + 1] : 0);
            off += 2;
            continue;
        }
        printf("0x%04zx\t%zu\top=%u", off, sz, g_opcode);
        for (unsigned k = 0; k < g_count; k++) {
            printf(" %s:%lld", kind_label(g_kind[k]), (long long)g_value[k]);
        }
        printf("\n");
        off += sz;
    }
}

static void *make_triple(void *lib, const char *triple_str, uint8_t storage[512]) {
    TripleCtor ctor = (TripleCtor)dlsym(lib, "_ZN4llvm6TripleC1ERKNS_5TwineE");
    if (!ctor) return NULL;
    uint8_t twine[24];
    memset(twine, 0, sizeof twine);
    *(const char **)twine = triple_str;
    twine[16] = 3;
    twine[17] = 1;
    memset(storage, 0, 512);
    ctor(storage, twine);
    return storage;
}

static int inspect_meta(void *lib, const char *arch, const char *mode) {
    const char *triple = NULL;
    if (init_arch(lib, arch, &triple) != 0) return 1;
    GetTargetFromTriple get_target = (GetTargetFromTriple)dlsym(lib, "LLVMGetTargetFromTriple");
    void *target = NULL;
    char *err = NULL;
    if (get_target(triple, &target, &err) != 0 || !target) return 1;
    void **slots = (void **)target;

    Ctor0 mk_ii = (Ctor0)slots[TARGET_MCINSTRINFO_CTOR];
    Ctor1 mk_ri = (Ctor1)slots[TARGET_MCREGINFO_CTOR];
    if (!mk_ii || !mk_ri) return 1;

    uint64_t *mii = (uint64_t *)mk_ii();
    const uint8_t *desc = (const uint8_t *)(uintptr_t)mii[0];
    unsigned num_ops = (unsigned)mii[5];
    uint8_t triple_buf[512];
    void *t = make_triple(lib, triple, triple_buf);
    uint64_t *mri = t ? (uint64_t *)mk_ri(t) : NULL;
    const uint8_t *regdesc = mri ? (const uint8_t *)(uintptr_t)mri[0] : NULL;
    unsigned num_regs = mri ? (unsigned)(mri[1] & 0xffffffffu) : 0;
    const uint8_t *classes = mri ? (const uint8_t *)(uintptr_t)mri[3] : NULL;
    unsigned num_classes = mri ? (unsigned)(mri[4] & 0xffffffffu) : 0;
    const char *reg_strings = mri ? (const char *)(uintptr_t)mri[8] : NULL;
    const char *class_strings = mri ? (const char *)(uintptr_t)mri[9] : NULL;

    if (desc && num_ops > 0) {
        if (*(const uint16_t *)(desc + (size_t)INSTRDESC_STRIDE * (num_ops - 1)) != (uint16_t)(num_ops - 1)) {
            fprintf(stderr, "agx_llvm_oracle: MCInstrDesc stride %d failed validation for %s\n",
                    INSTRDESC_STRIDE, arch);
            return 1;
        }
    }

    if (strcmp(mode, "summary") == 0) {
        printf("%s\topcodes=%u\tregisters=%u\tregclasses=%u\n",
               arch, num_ops, num_regs, num_classes);
        return 0;
    }
    if (!mri || !classes || !regdesc || !reg_strings || !class_strings) {
        fprintf(stderr, "agx_llvm_oracle: MCRegisterInfo unavailable\n");
        return 1;
    }

    if (strcmp(mode, "classes") == 0) {
        for (unsigned c = 0; c < num_classes; c++) {
            const uint8_t *rc = classes + (size_t)REGCLASS_STRIDE * c;
            uint16_t id = *(const uint16_t *)(rc + 24);
            if (id != (uint16_t)c) {
                fprintf(stderr, "agx_llvm_oracle: MCRegisterClass stride %d failed at %u\n",
                        REGCLASS_STRIDE, c);
                return 1;
            }
            uint32_t name_idx = *(const uint32_t *)(rc + 16);
            uint16_t bits = *(const uint16_t *)(rc + 28);
            uint16_t nregs = *(const uint16_t *)(rc + 20);
            printf("%u\t%s\t%u\t%u\n", id, class_strings + name_idx, bits, nregs);
        }
        return 0;
    }
    if (strcmp(mode, "regs") == 0) {
        for (unsigned r = 0; r < num_regs; r++) {
            uint32_t name_idx = *(const uint32_t *)(regdesc + 24 * r);
            printf("%u\t%s\n", r, reg_strings + name_idx);
        }
        return 0;
    }
    fprintf(stderr, "agx_llvm_oracle: unknown meta mode '%s'\n", mode);
    return 1;
}

static int verify_tsv(void *lib, const char *arch, const char *cpu, const char *tsv_path) {
    void *dc = create_disassembler(lib, arch, cpu);
    if (!dc) return 1;
    DisasmInstruction dis = (DisasmInstruction)dlsym(lib, "LLVMDisasmInstruction");
    FILE *f = fopen(tsv_path, "r");
    if (!f) {
        fprintf(stderr, "agx_llvm_oracle: cannot open %s\n", tsv_path);
        return 1;
    }
    char line[4096];
    char scratch[256];
    size_t checked = 0, matched = 0, length_mismatches = 0, decode_failures = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\0') continue;
        char *tab1 = strchr(line, '\t');
        if (!tab1) continue;
        *tab1 = '\0';
        char *tab2 = strchr(tab1 + 1, '\t');
        if (!tab2) continue;
        *tab2 = '\0';
        size_t expected_len = (size_t)strtoul(tab1 + 1, NULL, 10);
        uint8_t *bytes = NULL;
        size_t len = 0;
        if (parse_hex(line, &bytes, &len) != 0 || len == 0) {
            free(bytes);
            continue;
        }
        checked++;
        g_captured = 0;
        size_t sz = dis(dc, bytes, len, 0, scratch, sizeof scratch);
        if (sz == 0) {
            decode_failures++;
            if (decode_failures <= 10) {
                fprintf(stderr, "FAIL decode: word=%s expected_len=%zu\n", line, expected_len);
            }
        } else if (sz != expected_len) {
            length_mismatches++;
            if (length_mismatches <= 10) {
                fprintf(stderr, "FAIL length: word=%s expected=%zu llvm=%zu op=%u\n",
                        line, expected_len, sz, g_opcode);
            }
        } else {
            matched++;
        }
        free(bytes);
    }
    fclose(f);
    printf("verify-tsv %s (%s): checked=%zu matched=%zu length_mismatches=%zu decode_failures=%zu\n",
           arch, cpu, checked, matched, length_mismatches, decode_failures);
    return (length_mismatches == 0 && decode_failures == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: agx_llvm_oracle <probe | dis <arch> <cpu> <hex> | "
                "dis-file <arch> <cpu> <file> [off] [len] | "
                "verify-tsv <arch> <cpu> <words.tsv> | meta <arch> <summary|classes|regs>>\n");
        return 2;
    }
    void *lib = open_libllvm();
    if (!lib) return 1;

    if (strcmp(argv[1], "probe") == 0) {
        int rc = 0;
        rc |= inspect_meta(lib, "agx2", "summary");
        rc |= inspect_meta(lib, "agx3", "summary");
        void *dc2 = create_disassembler(lib, "agx2", "g14s");
        void *dc3 = create_disassembler(lib, "agx3", "g15g");
        printf("disassembler\tagx2=%s\tagx3=%s\n", dc2 ? "ok" : "fail", dc3 ? "ok" : "fail");
        return (rc == 0 && dc2 && dc3) ? 0 : 1;
    }
    if (strcmp(argv[1], "meta") == 0 && argc >= 4) {
        return inspect_meta(lib, argv[2], argv[3]);
    }
    if (strcmp(argv[1], "dis") == 0 && argc >= 5) {
        void *dc = create_disassembler(lib, argv[2], argv[3]);
        if (!dc) return 1;
        uint8_t *bytes = NULL;
        size_t len = 0;
        if (parse_hex(argv[4], &bytes, &len) != 0) {
            fprintf(stderr, "agx_llvm_oracle: invalid hex string\n");
            return 2;
        }
        decode_stream(lib, dc, bytes, len, 0);
        free(bytes);
        return 0;
    }
    if (strcmp(argv[1], "dis-file") == 0 && argc >= 5) {
        void *dc = create_disassembler(lib, argv[2], argv[3]);
        if (!dc) return 1;
        FILE *f = fopen(argv[4], "rb");
        if (!f) { fprintf(stderr, "agx_llvm_oracle: cannot open %s\n", argv[4]); return 1; }
        fseek(f, 0, SEEK_END);
        long fsz = ftell(f);
        size_t off = argc >= 6 ? (size_t)strtoull(argv[5], NULL, 0) : 0;
        size_t len = argc >= 7 ? (size_t)strtoull(argv[6], NULL, 0)
                               : (fsz > (long)off ? (size_t)(fsz - (long)off) : 0);
        fseek(f, (long)off, SEEK_SET);
        uint8_t *buf = (uint8_t *)malloc(len + 1);
        size_t got = fread(buf, 1, len, f);
        fclose(f);
        decode_stream(lib, dc, buf, got, off);
        free(buf);
        return 0;
    }
    if (strcmp(argv[1], "verify-tsv") == 0 && argc >= 5) {
        return verify_tsv(lib, argv[2], argv[3], argv[4]);
    }
    fprintf(stderr, "agx_llvm_oracle: invalid arguments\n");
    return 2;
}
