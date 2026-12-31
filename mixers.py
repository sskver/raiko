"""Offline search and packer for 6-bit (and 5-bit) mixer matrices from BF16 safetensors, weighted by per-column activation RMS.

Requires gcc with OpenMP (compiles a small C kernel into /tmp on first run; Python stdlib only).

Usage:
  python3 mixers.py --check-pack
  python3 mixers.py BF16_DIR --acts-dir ACTS_DIR [--export mixers_q6.safetensors] [--export-only]

ACTS_DIR holds acts_agent.bin and acts_code.bin, each 40 x (2048 + 4096) little-endian f32 RMS in GGUF column order.
"""
import argparse, ctypes, hashlib, json, math, os, struct, subprocess, sys, tempfile, time

C_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static inline float bf16_to_f32(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f32_to_f16(float x) { _Float16 h = (_Float16)x; uint16_t u; memcpy(&u, &h, 2); return u; }
static inline float f16_to_f32(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float)h; }
static inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline int spine_head(int h) { return h / 2 + (h % 2) * 16; }

static inline void to_q8(const float *w, float *out) {
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) { float a = fabsf(w[i]); if (a > amax) amax = a; }
    float d = f16_to_f32(f32_to_f16(amax / 127.0f));
    if (d == 0.0f) { memset(out, 0, 128); return; }
    float inv = 1.0f / d;
    for (int i = 0; i < 32; i++) out[i] = clampf(roundf(w[i] * inv), -127.0f, 127.0f) * d;
}

static inline void quant_4step(const float *src, int bits, float *out) {
    float min_q = -(float)(1 << (bits - 1)), max_q = (float)((1 << (bits - 1)) - 1), gain = (float)(1 << (8 - bits));
    float peak = 0.0f;
    for (int i = 0; i < 32; i++) if (fabsf(src[i]) > fabsf(peak)) peak = src[i];
    if (peak == 0.0f) { memset(out, 0, 128); return; }
    float steps[4] = { min_q, max_q, min_q - 1.5f, max_q + 1.5f };
    float best_err = INFINITY, best_s = 0.0f;
    for (int c = 0; c < 4; c++) {
        float first = peak / steps[c], inv1 = 1.0f / first, over = 0.0f, under = 0.0f;
        for (int i = 0; i < 32; i++) { float q = clampf(roundf(src[i] * inv1), min_q, max_q); over += src[i] * q; under += q * q; }
        if (under == 0.0f) continue;
        float s = f16_to_f32(f32_to_f16((over / under) / gain)) * gain;
        if (s == 0.0f) continue;
        float inv = 1.0f / s, err = 0.0f;
        for (int i = 0; i < 32; i++) { float d = src[i] - clampf(roundf(src[i] * inv), min_q, max_q) * s; err += d * d; }
        if (err < best_err) { best_err = err; best_s = s; }
    }
    if (best_s == 0.0f) { memset(out, 0, 128); return; }
    float inv = 1.0f / best_s;
    for (int i = 0; i < 32; i++) out[i] = clampf(roundf(src[i] * inv), min_q, max_q) * best_s;
}

static inline void quant_grid(const float *src, const float *u, int bits, int8_t *q_out, uint16_t *s_bits_out, float *deq_out) {
    float half = (float)(1 << (bits - 1)), min_q = -half, max_q = half - 1.0f, gain = (float)(1 << (8 - bits));
    float peak = 0.0f;
    for (int i = 0; i < 32; i++) if (fabsf(src[i]) > fabsf(peak)) peak = src[i];
    if (peak == 0.0f) {
        if (q_out) memset(q_out, 0, 32);
        if (s_bits_out) *s_bits_out = 0;
        if (deq_out) memset(deq_out, 0, 128);
        return;
    }
    float best_err = INFINITY, best_s = 0.0f;
    uint16_t best_bits = 0;
    for (int sign = 0; sign < 2; sign++) {
        float base = sign == 0 ? -half : max_q;
        for (int k = 0; k < 16; k++) {
            float s_cur = peak / (base * (1.0f - 0.04f * (float)k));
            if (s_cur == 0.0f || !isfinite(s_cur)) continue;
            for (int it = 0; it < 2; it++) {
                float inv = 1.0f / s_cur, over = 0.0f, under = 0.0f;
                for (int i = 0; i < 32; i++) {
                    float q = clampf(roundf(src[i] * inv), min_q, max_q), uq = u[i] * q;
                    over += uq * src[i]; under += uq * q;
                }
                if (under <= 0.0f) break;
                s_cur = over / under;
            }
            uint16_t b16 = f32_to_f16(s_cur / gain);
            float s = f16_to_f32(b16) * gain;
            if (s == 0.0f) continue;
            float inv = 1.0f / s, err = 0.0f;
            for (int i = 0; i < 32; i++) { float d = src[i] - clampf(roundf(src[i] * inv), min_q, max_q) * s; err += u[i] * d * d; }
            if (err < best_err) { best_err = err; best_bits = b16; best_s = s; }
        }
    }
    if (s_bits_out) *s_bits_out = best_bits;
    float inv = best_s == 0.0f ? 0.0f : 1.0f / best_s;
    for (int i = 0; i < 32; i++) {
        float q = best_s == 0.0f ? 0.0f : clampf(roundf(src[i] * inv), min_q, max_q);
        if (q_out) q_out[i] = (int8_t)q;
        if (deq_out) deq_out[i] = q * best_s;
    }
}

int eval_tensor(const char *path, uint64_t offset, int rows, int cols, int reorder_ssm_cols,
                const float *rms_eval, const float *rms_opt, double *res) {
    FILE *f = fopen(path, "rb");
    if (!f || fseeko(f, (off_t)offset, SEEK_SET) != 0) { if (f) fclose(f); return -1; }
    size_t n = (size_t)rows * (size_t)cols;
    uint16_t *buf = (uint16_t *)malloc(n * 2);
    if (!buf || fread(buf, 2, n, f) != n) { free(buf); fclose(f); return -2; }
    fclose(f);
    float *ue = (float *)malloc((size_t)cols * 4), *uo = (float *)malloc((size_t)cols * 4), ones[32];
    for (int i = 0; i < 32; i++) ones[i] = 1.0f;
    for (int c = 0; c < cols; c++) { float a = rms_eval ? rms_eval[c] : 1.0f, b = rms_opt ? rms_opt[c] : 1.0f; ue[c] = a * a; uo[c] = b * b; }
    double tot[10] = {0};
    #pragma omp parallel
    {
        double ltot[10] = {0};
        float *row_f = (float *)malloc((size_t)cols * 4);
        #pragma omp for schedule(static)
        for (int r = 0; r < rows; r++) {
            const uint16_t *rb = buf + (size_t)r * (size_t)cols;
            if (reorder_ssm_cols) {
                for (int h = 0; h < 32; h++) {
                    int g = spine_head(h);
                    for (int j = 0; j < 128; j++) row_f[g * 128 + j] = bf16_to_f32(rb[h * 128 + j]);
                }
            } else {
                for (int c = 0; c < cols; c++) row_f[c] = bf16_to_f32(rb[c]);
            }
            for (int c = 0; c < cols; c += 32) {
                const float *w = row_f + c, *ev = ue + c, *op = uo + c;
                float w8[32], out[32];
                for (int i = 0; i < 32; i++) ltot[0] += (double)ev[i] * w[i] * w[i];
                to_q8(w, w8);
                for (int i = 0; i < 32; i++) { double d = w[i] - w8[i]; ltot[1] += (double)ev[i] * d * d; }
                for (int bi = 0; bi < 2; bi++) {
                    int bits = bi == 0 ? 6 : 5, base = 2 + bi * 4;
                    quant_4step(w8, bits, out);
                    for (int i = 0; i < 32; i++) { double d = w[i] - out[i]; ltot[base] += (double)ev[i] * d * d; }
                    quant_4step(w, bits, out);
                    for (int i = 0; i < 32; i++) { double d = w[i] - out[i]; ltot[base + 1] += (double)ev[i] * d * d; }
                    quant_grid(w, ones, bits, NULL, NULL, out);
                    for (int i = 0; i < 32; i++) { double d = w[i] - out[i]; ltot[base + 2] += (double)ev[i] * d * d; }
                    quant_grid(w, op, bits, NULL, NULL, out);
                    for (int i = 0; i < 32; i++) { double d = w[i] - out[i]; ltot[base + 3] += (double)ev[i] * d * d; }
                }
            }
        }
        free(row_f);
        #pragma omp critical
        for (int k = 0; k < 10; k++) tot[k] += ltot[k];
    }
    memcpy(res, tot, sizeof(tot));
    free(buf); free(ue); free(uo);
    return 0;
}

void pack_q6_bf16(const uint16_t *bf16, int rows, int cols, const float *rms, uint8_t *out_low, uint8_t *out_high, uint16_t *out_scales) {
    float *u_col = (float *)malloc((size_t)cols * 4);
    for (int c = 0; c < cols; c++) { float r = rms ? rms[c] : 1.0f; u_col[c] = r * r; }
    int ppr = cols / 1024;
    size_t pairs = (size_t)rows * (size_t)ppr;
    memset(out_low, 0, pairs * 512);
    memset(out_high, 0, pairs * 256);
    #pragma omp parallel for schedule(static)
    for (size_t p = 0; p < pairs; p++) {
        int r = (int)(p / (size_t)ppr), col0 = (int)(p % (size_t)ppr) * 1024;
        const uint16_t *src = bf16 + (size_t)r * (size_t)cols + col0;
        uint8_t *low = out_low + p * 512, *high = out_high + p * 256;
        uint16_t *scales = out_scales + p * 32;
        for (int g = 0; g < 32; g++) {
            float w[32]; int8_t q[32]; uint16_t sb = 0;
            for (int i = 0; i < 32; i++) w[i] = bf16_to_f32(src[g * 32 + i]);
            quant_grid(w, u_col + col0 + g * 32, 6, q, &sb, NULL);
            scales[g] = sb;
            int odd = (g * 32) / 512;
            for (int i = 0; i < 32; i++) {
                int at = (g * 32 + i) % 512;
                uint8_t qb = (uint8_t)q[i];
                low[at] |= (uint8_t)((qb & 15u) << (4 - 4 * odd));
                high[(at / 16) * 8 + odd * 4 + (at % 4)] |= (uint8_t)(((qb >> 4) & 3u) << ((at / 4 % 4) * 2));
            }
        }
    }
    free(u_col);
}
"""

GROUPS = [
    ("ssm-in",   ["linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight"], True,  False),
    ("ssm-out",  ["linear_attn.out_proj.weight"],                                     False, True),
    ("attn-in",  ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"], True, False),
    ("attn-out", ["self_attn.o_proj.weight"],                                         False, False),
]

def load_lib():
    h = hashlib.sha256(C_SRC.encode()).hexdigest()[:12]
    so = os.path.join(tempfile.gettempdir(), f"raiko_mixers_{h}.so")
    if not os.path.exists(so):
        c_path = so[:-3] + ".c"
        open(c_path, "w").write(C_SRC)
        for flags in (["-O3", "-mavx2", "-mfma", "-mf16c", "-fopenmp"], ["-O3", "-fopenmp"]):
            if subprocess.run(["gcc", *flags, "-shared", "-fPIC", c_path, "-lm", "-o", so]).returncode == 0:
                break
        else:
            raise RuntimeError("gcc failed to compile mixers kernel")
    lib = ctypes.CDLL(so)
    lib.eval_tensor.argtypes = [ctypes.c_char_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)]
    lib.pack_q6_bf16.argtypes = [ctypes.POINTER(ctypes.c_uint16), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                                 ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint16)]
    return lib

def spine_head(h): return h // 2 + (h % 2) * 16
def to_c(arr): return (ctypes.c_float * len(arr))(*arr)

def load_acts(path):
    raw = open(path, "rb").read()
    assert len(raw) == 40 * (2048 + 4096) * 4, f"{path}: bad size {len(raw)}"
    ins, outs, off = [], [], 0
    for _ in range(40):
        ins.append(list(struct.unpack_from("<2048f", raw, off))); off += 2048 * 4
        outs.append(list(struct.unpack_from("<4096f", raw, off))); off += 4096 * 4
    return ins, outs

def combine_acts(la, lc):
    out = []
    for a, c in zip(la, lc):
        sa = len(a) / max(sum(x * x for x in a), 1e-12)
        sc = len(c) / max(sum(y * y for y in c), 1e-12)
        out.append([math.sqrt(0.5 * (x * x * sa + y * y * sc)) for x, y in zip(a, c)])
    return out

def open_index(bf16_dir):
    wm = json.load(open(os.path.join(bf16_dir, "model.safetensors.index.json")))["weight_map"]
    headers = {}
    def meta(key):
        sh = wm[key]
        if sh not in headers:
            p = os.path.join(bf16_dir, sh)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                headers[sh] = (p, 8 + n, json.loads(f.read(n)))
        p, base, h = headers[sh]
        m = h[key]
        assert m["dtype"] == "BF16", f"{key} is {m['dtype']}"
        return p, base + m["data_offsets"][0], m["shape"][0], m["shape"][1]
    return wm, meta

def read_raw(p, off, rows, cols):
    with open(p, "rb") as f:
        f.seek(off)
        return f.read(rows * cols * 2)

def run_eval(lib, wm, meta, ev_in, ev_out, op_in, op_out, title):
    t0, gsums = time.time(), {g: [0.0] * 10 for g, _, _, _ in GROUPS}
    for l in range(40):
        for gname, sufs, is_in, reorder in GROUPS:
            for suf in sufs:
                k = f"model.language_model.layers.{l}.{suf}"
                if k not in wm: continue
                p, off, rows, cols = meta(k)
                res = (ctypes.c_double * 10)()
                assert lib.eval_tensor(p.encode(), off, rows, cols, int(reorder),
                                       to_c(ev_in[l] if is_in else ev_out[l]),
                                       to_c(op_in[l] if is_in else op_out[l]), res) == 0
                for i in range(10): gsums[gname][i] += res[i]
    print(f"\n=== {title} ({time.time() - t0:.1f}s) ===")
    fmt = lambda lbl, s: print(
        f"  {lbl:<10} | Q8:{math.sqrt(s[1]/s[0]):.5f} | "
        f"Q6 q8:{math.sqrt(s[2]/s[0]):.5f} bf16_4:{math.sqrt(s[3]/s[0]):.5f}({(1-s[3]/s[2])*100:+5.1f}%) "
        f"grid:{math.sqrt(s[4]/s[0]):.5f}({(1-s[4]/s[2])*100:+5.1f}%) wtd:{math.sqrt(s[5]/s[0]):.5f}({(1-s[5]/s[2])*100:+5.1f}%) | "
        f"Q5 q8:{math.sqrt(s[6]/s[0]):.5f} wtd:{math.sqrt(s[9]/s[0]):.5f}({(1-s[9]/s[6])*100:+5.1f}%)"
    )
    tot = [0.0] * 10
    for gname, _, _, _ in GROUPS:
        fmt(gname, gsums[gname])
        for i in range(10): tot[i] += gsums[gname][i]
    fmt("ALL 4", tot)

def export_q6(lib, wm, meta, op_in, op_out, out_path):
    t0, entries = time.time(), []
    for l in range(40):
        if f"model.language_model.layers.{l}.self_attn.q_proj.weight" in wm:
            in_b = b"".join(read_raw(*meta(f"model.language_model.layers.{l}.self_attn.{s}_proj.weight")) for s in ("q", "k", "v"))
            out_b = read_raw(*meta(f"model.language_model.layers.{l}.self_attn.o_proj.weight"))
            in_rows = 9216
        else:
            qkv = read_raw(*meta(f"model.language_model.layers.{l}.linear_attn.in_proj_qkv.weight"))
            z = read_raw(*meta(f"model.language_model.layers.{l}.linear_attn.in_proj_z.weight"))
            hb = 128 * 2048 * 2
            v_dst, z_dst = [None] * 32, [None] * 32
            for h in range(32):
                g = spine_head(h)
                v_dst[g] = qkv[4096 * 4096 + h * hb : 4096 * 4096 + (h + 1) * hb]
                z_dst[g] = z[h * hb : (h + 1) * hb]
            in_b, in_rows = qkv[:4096 * 4096] + b"".join(v_dst) + b"".join(z_dst), 12288
            o_src = memoryview(read_raw(*meta(f"model.language_model.layers.{l}.linear_attn.out_proj.weight")))
            o_buf, chb = bytearray(len(o_src)), 128 * 2
            for r in range(2048):
                rb = r * 4096 * 2
                for h in range(32):
                    g = spine_head(h)
                    o_buf[rb + g * chb : rb + (g + 1) * chb] = o_src[rb + h * chb : rb + (h + 1) * chb]
            out_b = bytes(o_buf)
        for kind, raw, rows, cols, rms in [("input", in_b, in_rows, 2048, op_in[l]), ("output", out_b, 2048, 4096, op_out[l])]:
            bf16 = (ctypes.c_uint16 * (rows * cols)).from_buffer_copy(raw)
            low, high, scales = (ctypes.c_uint8 * (rows * cols // 2))(), (ctypes.c_uint8 * (rows * cols // 4))(), (ctypes.c_uint16 * (rows * cols // 32))()
            lib.pack_q6_bf16(bf16, rows, cols, to_c(rms), low, high, scales)
            entries += [(f"blk.{l}.{kind}.low", "U8", [rows, cols // 2], bytes(low)),
                        (f"blk.{l}.{kind}.high", "U8", [rows, cols // 4], bytes(high)),
                        (f"blk.{l}.{kind}.scale", "F16", [rows, cols // 32], bytes(scales))]
        sys.stderr.write(f"\rpacking layer {l + 1}/40"); sys.stderr.flush()
    sys.stderr.write("\n")
    hdr, off = {}, 0
    for name, dt, sh, data in entries:
        hdr[name] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + len(data)]}; off += len(data)
    hb = json.dumps(hdr, separators=(",", ":")).encode()
    hb += b" " * ((-len(hb)) % 8)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for _, _, _, data in entries: f.write(data)
    print(f"wrote {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB, {len(entries)} tensors) in {time.time() - t0:.1f}s")

def check_pack(lib):
    rows, cols = 2, 2048
    bf16, vals = (ctypes.c_uint16 * (rows * cols))(), []
    for i in range(rows * cols):
        b16 = (struct.unpack("<I", struct.pack("<f", ((i * 73 + 19) % 2003) / 1000.0 - 1.0))[0] >> 16) & 0xffff
        bf16[i] = b16; vals.append(struct.unpack("<f", struct.pack("<I", b16 << 16))[0])
    low, high, scales = (ctypes.c_uint8 * (rows * cols // 2))(), (ctypes.c_uint8 * (rows * cols // 4))(), (ctypes.c_uint16 * (rows * cols // 32))()
    lib.pack_q6_bf16(bf16, rows, cols, to_c([1.0 + (c % 17) * 0.2 for c in range(cols)]), low, high, scales)
    lo_b, hi_b, sc_b = bytes(low), bytes(high), bytes(scales)
    worst = 0.0
    for i, want in enumerate(vals):
        pair, odd, at = i // 1024, (i // 512) % 2, i % 512
        lane, j = at // 16, (at // 4) % 4
        w = struct.unpack_from("<I", lo_b, pair * 512 + lane * 16 + j * 4)[0]
        top = struct.unpack_from("<I", hi_b, pair * 256 + lane * 8 + odd * 4)[0]
        all32 = (((w >> 2) if odd == 0 else (w << 2)) & 0x3c3c3c3c) | ((top << ((3 - j) * 2)) & 0xc0c0c0c0)
        b = struct.pack("<I", all32)[at % 4]
        worst = max(worst, abs((b - 256 if b >= 128 else b) * struct.unpack_from("<e", sc_b, (i // 32) * 2)[0] - want))
    assert worst < 0.05, worst
    print(f"check-pack ok (worst {worst:.4f})")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bf16_dir", nargs="?")
    ap.add_argument("--acts-dir")
    ap.add_argument("--export")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--check-pack", action="store_true")
    args = ap.parse_args()
    lib = load_lib()
    if args.check_pack: check_pack(lib)
    if not args.bf16_dir or not args.acts_dir: return
    in_a, out_a = load_acts(os.path.join(args.acts_dir, "acts_agent.bin"))
    in_c, out_c = load_acts(os.path.join(args.acts_dir, "acts_code.bin"))
    in_b, out_b = combine_acts(in_a, in_c), combine_acts(out_a, out_c)
    wm, meta = open_index(args.bf16_dir)
    if not args.export_only:
        run_eval(lib, wm, meta, in_a, out_a, in_b, out_b, "agent eval, weighted by both")
        run_eval(lib, wm, meta, in_c, out_c, in_b, out_b, "code eval,  weighted by both")
        run_eval(lib, wm, meta, in_b, out_b, in_b, out_b, "both eval,  weighted by both")
    if args.export: export_q6(lib, wm, meta, in_b, out_b, args.export)

if __name__ == "__main__":
    main()
