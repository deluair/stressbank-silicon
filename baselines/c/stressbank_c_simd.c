/*
 * Matched NEON-C SIMD baseline for deluair/stressbank-silicon.
 * Compile: clang -O3 -mcpu=native -Wall -Wextra -Werror \
 *          baselines/c/stressbank_c_simd.c -lm -o baselines/c/stressbank_c_simd
 *
 * 100% fair, unhandicapped C+NEON baseline (strict IEEE-754, NO -ffast-math):
 *   - Identical STB1 -> STBO (+ STBM probe) protocol, validation, TOCTOU-free
 *     private-copy input read, (st_dev, st_ino) opened-fd aliasing guard BEFORE
 *     deferred ftruncate, input & post-compute 0x7FF finiteness guard, and
 *     deterministic exit codes (0..7).
 *   - Identical precomputed inv_rwa[b], cap0[b], inv_total_rwa, inv_nb inside timer.
 *   - Identical Stage 1 optimizations: 2-obs-wide NEON bank means saved in Pass 1A
 *     (eliminating Pass 1B mean recomputation) and 12-register symmetric upper-
 *     triangle G[6x6] accumulation with restrict pointers.
 *   - Identical 2-wide NEON 2-way Estrin polynomial vec_log (with branchless 2^54
 *     subnormal normalization) and vec_sincos (3-part Cody-Waite + degree-15/16
 *     Estrin Taylor + branchless quadrant reconstruction).
 *   - Identical Stage 3 optimizations: L1-packed 80B/bank AoS bank_hot and
 *     32B/bank mc_acc_hot tables, 2-scenario zero-waste 54-pair Box-Muller,
 *     2-wide NEON 5x5 Cholesky AR(1) macro recursion, factored prov_rate +
 *     deferred inv_rwa/loans/asset multiplies, and register-pinned syscap[0..8].
 */

#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN    0x31425453u
#define MAGIC_OUT   0x4F425453u
#define MAGIC_PROBE 0x4D425453u
#define VERSION     1u

#define MAX_BANKS    100000ull
#define MAX_OBS      10000000ull
#define MAX_QUARTERS 4096u
#define MAX_DK_LAG   12u
#define MAX_MC       1000000ull
#define MAX_PROBE    1000000ull
#define MAX_IN_BYTES (1024ull * 1024ull * 1024ull)

#define N_MACRO      5
#define P_REG        6
#define HORIZON_Q    9

#define MC_UNEMP_FLOOR 2.0
#define MC_BBB_FLOOR   0.2
#define TRIG_MAX_ABS   524288.0
#define TWO_PI         6.283185307179586476925286766559

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint64_t n_banks;
    uint64_t n_obs;
    uint32_t n_quarters;
    uint32_t dk_lag;
    uint64_t n_mc;
    uint64_t mc_seed;
    uint32_t flags;
    uint32_t reserved0;
    double   tax_rate;
    double   reserve_build_k;
    double   cet1_thresh_min;
    double   cet1_thresh_buf;
    uint64_t reserved[5];
} InHeader;

typedef struct __attribute__((packed)) {
    uint32_t magic;
    uint32_t version;
    uint64_t n_banks;
    uint64_t n_obs;
    uint64_t n_mc;
    uint64_t compute_ticks;
    uint64_t cntfrq_hz;
    uint64_t stage1_ticks;
    uint64_t stage2_ticks;
    uint64_t stage3_ticks;
    double   nco_r2_within;
    double   ppnr_r2_within;
    double   base_sys_cet1_min;
    double   sev_sys_cet1_min;
    double   sev_breach_45_share;
    double   sev_breach_70_share;
    uint64_t reserved;
} OutHeader;

_Static_assert(sizeof(InHeader) == 128, "InHeader must be 128 bytes");
_Static_assert(sizeof(OutHeader) == 128, "OutHeader must be 128 bytes");

static inline uint64_t read_timer_ticks(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_timer_freq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline int is_finite_f64_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFull) != 0x7FFull;
}

static int check_finite_array(const double *arr, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        if (!is_finite_f64_bits(arr[i])) return 0;
    }
    return 1;
}

static int read_exact_all(int fd, uint8_t *dst, uint64_t nbytes) {
    uint64_t done = 0;
    while (done < nbytes) {
        size_t chunk = (size_t)((nbytes - done) > (1ull << 26) ? (1ull << 26) : (nbytes - done));
        ssize_t got = read(fd, dst + done, chunk);
        if (got < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (got == 0) return 0;
        done += (uint64_t)got;
    }
    return 1;
}

static int write_exact_all(int fd, const uint8_t *src, uint64_t nbytes) {
    uint64_t done = 0;
    while (done < nbytes) {
        size_t chunk = (size_t)((nbytes - done) > (1ull << 26) ? (1ull << 26) : (nbytes - done));
        ssize_t put = write(fd, src + done, chunk);
        if (put < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (put == 0) return 0;
        done += (uint64_t)put;
    }
    return 1;
}

/* Exact 2-wide NEON 2-way Estrin polynomial ln(x) matching dist/stressbank_arm64 (incl. subnormals) */
static inline float64x2_t neon_vec_log(float64x2_t x) {
    uint64x2_t bits0 = vreinterpretq_u64_f64(x);
    uint64x2_t raw_exp = vshrq_n_u64(bits0, 52);
    uint64x2_t is_sub = vceqq_u64(raw_exp, vdupq_n_u64(0));

    /* Branchless subnormal normalization: multiply subnormals by 2^54, bias 1077 */
    float64x2_t x_scaled = vmulq_f64(x, vdupq_n_f64(18014398509481984.0)); /* 2^54 */
    float64x2_t x_norm = vbslq_f64(is_sub, x_scaled, x);
    uint64x2_t bias = vbslq_u64(is_sub, vdupq_n_u64(1077ull), vdupq_n_u64(1023ull));

    uint64x2_t bits = vreinterpretq_u64_f64(x_norm);
    int64x2_t e_i = vreinterpretq_s64_u64(vsubq_u64(vshrq_n_u64(bits, 52), bias));
    float64x2_t e = vcvtq_f64_s64(e_i);

    uint64x2_t m_bits = vorrq_u64(
        vandq_u64(bits, vdupq_n_u64(0x000FFFFFFFFFFFFFull)),
        vdupq_n_u64(1023ull << 52)
    );
    float64x2_t m = vreinterpretq_f64_u64(m_bits);

    uint64x2_t gt = vcgtq_f64(m, vdupq_n_f64(1.4142135623730950488016887242097));
    m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    e = vbslq_f64(gt, vaddq_f64(e, vdupq_n_f64(1.0)), e);

    float64x2_t vone = vdupq_n_f64(1.0);
    float64x2_t u = vdivq_f64(vsubq_f64(m, vone), vaddq_f64(m, vone));
    float64x2_t w = vmulq_f64(u, u);
    float64x2_t w2 = vmulq_f64(w, w);

    /* 2-way Estrin even/odd Horner matching dist/stressbank_arm64 */
    float64x2_t pe = vdupq_n_f64(1.0 / 17.0);
    float64x2_t po = vdupq_n_f64(1.0 / 19.0);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), pe, w2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), po, w2);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 9.0),  pe, w2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), po, w2);
    pe = vfmaq_f64(vdupq_n_f64(1.0 / 5.0),  pe, w2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 7.0),  po, w2);
    pe = vfmaq_f64(vone,                    pe, w2);
    po = vfmaq_f64(vdupq_n_f64(1.0 / 3.0),  po, w2);
    float64x2_t p = vfmaq_f64(pe, po, w);

    float64x2_t lnm = vmulq_f64(vmulq_f64(u, vdupq_n_f64(2.0)), p);
    float64x2_t res = vfmaq_f64(lnm, e, vdupq_n_f64(1.90821492927058770002e-10));
    res = vfmaq_f64(res, e, vdupq_n_f64(0.693147180369123816490));
    return res;
}

/* Exact 2-wide NEON Cody-Waite + 2-way Estrin Taylor sincos matching dist/stressbank_arm64 */
static inline void neon_vec_sincos(float64x2_t x, float64x2_t *cos_out, float64x2_t *sin_out) {
    float64x2_t kf = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(0.63661977236758134307553505349006)));
    uint64x2_t ki = vreinterpretq_u64_s64(vcvtq_s64_f64(kf));

    float64x2_t r = vfmsq_f64(x, kf, vdupq_n_f64(1.57079632673412561417e+00));
    r = vfmsq_f64(r, kf, vdupq_n_f64(6.07710050650619224932e-11));
    r = vfmsq_f64(r, kf, vdupq_n_f64(2.02226624879595063154e-21));
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);

    float64x2_t se = vdupq_n_f64(-1.0 / 1307674368000.0); /* -1/15! */
    float64x2_t so = vdupq_n_f64( 1.0 / 6227020800.0);    /* +1/13! */
    se = vfmaq_f64(vdupq_n_f64(-1.0 / 39916800.0), se, r4);
    so = vfmaq_f64(vdupq_n_f64( 1.0 / 362880.0),   so, r4);
    se = vfmaq_f64(vdupq_n_f64(-1.0 / 5040.0),     se, r4);
    so = vfmaq_f64(vdupq_n_f64( 1.0 / 120.0),      so, r4);
    se = vfmaq_f64(vdupq_n_f64(-1.0 / 6.0),        se, r4);
    float64x2_t sp = vfmaq_f64(se, so, r2);
    float64x2_t s = vfmaq_f64(r, vmulq_f64(r, r2), sp);

    float64x2_t ce = vdupq_n_f64(-1.0 / 87178291200.0);   /* -1/14! */
    float64x2_t co = vdupq_n_f64( 1.0 / 20922789888000.0);/* +1/16! */
    ce = vfmaq_f64(vdupq_n_f64(-1.0 / 3628800.0),   ce, r4);
    co = vfmaq_f64(vdupq_n_f64( 1.0 / 479001600.0), co, r4);
    ce = vfmaq_f64(vdupq_n_f64(-1.0 / 720.0),       ce, r4);
    co = vfmaq_f64(vdupq_n_f64( 1.0 / 40320.0),     co, r4);
    ce = vfmaq_f64(vdupq_n_f64(-0.5),               ce, r4);
    co = vfmaq_f64(vdupq_n_f64( 1.0 / 24.0),        co, r4);
    float64x2_t cp = vfmaq_f64(ce, co, r2);
    float64x2_t c = vfmaq_f64(vdupq_n_f64(1.0), r2, cp);

    uint64x2_t u1 = vdupq_n_u64(1ull);
    uint64x2_t u2 = vdupq_n_u64(2ull);
    uint64x2_t sgn = vdupq_n_u64(0x8000000000000000ull);

    uint64x2_t swap = vceqq_u64(vandq_u64(ki, u1), u1);
    float64x2_t c_abs = vbslq_f64(swap, s, c);
    float64x2_t s_abs = vbslq_f64(swap, c, s);

    uint64x2_t sin_neg = vandq_u64(vceqq_u64(vandq_u64(ki, u2), u2), sgn);
    uint64x2_t cos_neg = vandq_u64(vceqq_u64(vandq_u64(vaddq_u64(ki, u1), u2), u2), sgn);

    *cos_out = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(c_abs), cos_neg));
    *sin_out = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(s_abs), sin_neg));
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double u01_from_u64(uint64_t z) {
    return ((double)(z >> 11) + 0.5) * 1.1102230246251565404236316680908e-16;
}

static int cholesky_solve_inv6(
    const double G[P_REG * P_REG],
    const double g[P_REG],
    double theta[P_REG],
    double G_inv[P_REG * P_REG]
) {
    double L[P_REG * P_REG];
    memset(L, 0, sizeof(L));
    for (int i = 0; i < P_REG; i++) {
        for (int j = 0; j <= i; j++) {
            double s = G[i * P_REG + j];
            for (int k = 0; k < j; k++) s -= L[i * P_REG + k] * L[j * P_REG + k];
            if (i == j) {
                double piv_tol = G[i * P_REG + i] * 1e-12;
                if (piv_tol < 1e-30) piv_tol = 1e-30;
                if (!(s > piv_tol)) return 0;
                L[i * P_REG + j] = sqrt(s);
            } else {
                L[i * P_REG + j] = s / L[j * P_REG + j];
            }
        }
    }
    double w[P_REG];
    for (int i = 0; i < P_REG; i++) {
        double s = g[i];
        for (int k = 0; k < i; k++) s -= L[i * P_REG + k] * w[k];
        w[i] = s / L[i * P_REG + i];
    }
    for (int i = P_REG - 1; i >= 0; i--) {
        double s = w[i];
        for (int k = i + 1; k < P_REG; k++) s -= L[k * P_REG + i] * theta[k];
        theta[i] = s / L[i * P_REG + i];
    }
    double Linv[P_REG * P_REG];
    memset(Linv, 0, sizeof(Linv));
    for (int j = 0; j < P_REG; j++) {
        Linv[j * P_REG + j] = 1.0 / L[j * P_REG + j];
        for (int i = j + 1; i < P_REG; i++) {
            double s = 0.0;
            for (int k = j; k < i; k++) s -= L[i * P_REG + k] * Linv[k * P_REG + j];
            Linv[i * P_REG + j] = s / L[i * P_REG + i];
        }
    }
    for (int i = 0; i < P_REG; i++) {
        for (int j = 0; j < P_REG; j++) {
            double s = 0.0;
            int k0 = (i > j) ? i : j;
            for (int k = k0; k < P_REG; k++) s += Linv[k * P_REG + i] * Linv[k * P_REG + j];
            G_inv[i * P_REG + j] = s;
        }
    }
    return 1;
}

static void sandwich_se6(
    const double G_inv[P_REG * P_REG],
    const double M[P_REG * P_REG],
    double scale,
    double se_out[P_REG]
) {
    double tmp[P_REG * P_REG];
    for (int i = 0; i < P_REG; i++) {
        float64x2_t r0 = vdupq_n_f64(0.0);
        float64x2_t r1 = vdupq_n_f64(0.0);
        float64x2_t r2 = vdupq_n_f64(0.0);
        for (int k = 0; k < P_REG; k++) {
            float64x2_t gk = vdupq_n_f64(G_inv[i * P_REG + k]);
            r0 = vfmaq_f64(r0, gk, vld1q_f64(&M[k * P_REG + 0]));
            r1 = vfmaq_f64(r1, gk, vld1q_f64(&M[k * P_REG + 2]));
            r2 = vfmaq_f64(r2, gk, vld1q_f64(&M[k * P_REG + 4]));
        }
        vst1q_f64(&tmp[i * P_REG + 0], r0);
        vst1q_f64(&tmp[i * P_REG + 2], r1);
        vst1q_f64(&tmp[i * P_REG + 4], r2);
    }
    for (int i = 0; i < P_REG; i++) {
        double v = 0.0;
        for (int k = 0; k < P_REG; k++) v += tmp[i * P_REG + k] * G_inv[k * P_REG + i];
        v *= scale;
        se_out[i] = (v > 0.0) ? sqrt(v) : 0.0;
    }
}

typedef struct {
    double my;
    double pad;
    double mz[6];
} BankMeans;

typedef struct {
    double asset;
    double loans;
    double inv_rwa;
    double cet1_0;
    double nco_0;
    double ppnr_0;
    double alpha_nco;
    double alpha_ppnr;
    double cap0;
    double pad;
} BankHot;

typedef struct {
    double mean;
    double worst;
    double b45;
    double b70;
} McAccHot;

_Static_assert(sizeof(BankMeans) == 64, "BankMeans must be 64 bytes (16B aligned)");
_Static_assert(sizeof(BankHot) == 80, "BankHot must be 80 bytes (16B aligned)");
_Static_assert(sizeof(McAccHot) == 32, "McAccHot must be 32 bytes (16B aligned)");

static int estimate_panel_fe_neon(
    uint64_t n_banks,
    uint64_t n_obs,
    uint32_t n_quarters,
    uint32_t dk_lag,
    const uint64_t * restrict bank_start,
    const uint64_t * restrict bank_count,
    const uint64_t * restrict obs_time_id,
    const double * restrict y,
    const double * restrict y_lag,
    const double * restrict x0,
    const double * restrict x1,
    const double * restrict x2,
    const double * restrict x3,
    const double * restrict x4,
    double * restrict H_time,
    BankMeans * restrict saved_means,
    double theta_out[P_REG],
    double se_bank_out[P_REG],
    double se_dk_out[P_REG],
    double * restrict alpha_out,
    double * restrict r2_out
) {
    /* 12 register-pinned upper-block-triangle accumulators for G[6x6], matching arm64 */
    float64x2_t G00 = vdupq_n_f64(0.0), G01 = vdupq_n_f64(0.0), G02 = vdupq_n_f64(0.0);
    float64x2_t G10 = vdupq_n_f64(0.0), G11 = vdupq_n_f64(0.0), G12 = vdupq_n_f64(0.0);
    float64x2_t G21 = vdupq_n_f64(0.0), G22 = vdupq_n_f64(0.0);
    float64x2_t G31 = vdupq_n_f64(0.0), G32 = vdupq_n_f64(0.0);
    float64x2_t G42 = vdupq_n_f64(0.0);
    float64x2_t G52 = vdupq_n_f64(0.0);
    float64x2_t g0 = vdupq_n_f64(0.0), g1 = vdupq_n_f64(0.0), g2 = vdupq_n_f64(0.0);
    double tss = 0.0;

    for (uint64_t b = 0; b < n_banks; b++) {
        uint64_t s = bank_start[b];
        uint64_t c = bank_count[b];
        uint64_t end = s + c;
        double inv_c = 1.0 / (double)c;

        /* 2-obs-wide NEON mean accumulation across contiguous SoA panel arrays */
        float64x2_t sy = vdupq_n_f64(0.0), syl = vdupq_n_f64(0.0);
        float64x2_t sx0 = vdupq_n_f64(0.0), sx1 = vdupq_n_f64(0.0);
        float64x2_t sx2 = vdupq_n_f64(0.0), sx3 = vdupq_n_f64(0.0), sx4 = vdupq_n_f64(0.0);
        uint64_t r = s;
        for (; r + 1 < end; r += 2) {
            sy  = vaddq_f64(sy,  vld1q_f64(y + r));
            syl = vaddq_f64(syl, vld1q_f64(y_lag + r));
            sx0 = vaddq_f64(sx0, vld1q_f64(x0 + r));
            sx1 = vaddq_f64(sx1, vld1q_f64(x1 + r));
            sx2 = vaddq_f64(sx2, vld1q_f64(x2 + r));
            sx3 = vaddq_f64(sx3, vld1q_f64(x3 + r));
            sx4 = vaddq_f64(sx4, vld1q_f64(x4 + r));
        }
        double my = vaddvq_f64(sy);
        float64x2_t m0 = (float64x2_t){vaddvq_f64(syl), vaddvq_f64(sx0)};
        float64x2_t m1 = (float64x2_t){vaddvq_f64(sx1), vaddvq_f64(sx2)};
        float64x2_t m2 = (float64x2_t){vaddvq_f64(sx3), vaddvq_f64(sx4)};
        if (r < end) {
            my += y[r];
            m0 = vaddq_f64(m0, (float64x2_t){y_lag[r], x0[r]});
            m1 = vaddq_f64(m1, (float64x2_t){x1[r], x2[r]});
            m2 = vaddq_f64(m2, (float64x2_t){x3[r], x4[r]});
        }
        my *= inv_c;
        float64x2_t vinv = vdupq_n_f64(inv_c);
        m0 = vmulq_f64(m0, vinv);
        m1 = vmulq_f64(m1, vinv);
        m2 = vmulq_f64(m2, vinv);

        /* Save bank means for Pass 1B (eliminates second mean pass!) */
        saved_means[b].my = my;
        vst1q_f64(&saved_means[b].mz[0], m0);
        vst1q_f64(&saved_means[b].mz[2], m1);
        vst1q_f64(&saved_means[b].mz[4], m2);

        for (r = s; r < end; r++) {
            double yt = y[r] - my;
            tss += yt * yt;
            float64x2_t z0 = vsubq_f64((float64x2_t){y_lag[r], x0[r]}, m0);
            float64x2_t z1 = vsubq_f64((float64x2_t){x1[r], x2[r]}, m1);
            float64x2_t z2 = vsubq_f64((float64x2_t){x3[r], x4[r]}, m2);
            float64x2_t vyt = vdupq_n_f64(yt);
            g0 = vfmaq_f64(g0, z0, vyt);
            g1 = vfmaq_f64(g1, z1, vyt);
            g2 = vfmaq_f64(g2, z2, vyt);

            G00 = vfmaq_laneq_f64(G00, z0, z0, 0);
            G01 = vfmaq_laneq_f64(G01, z1, z0, 0);
            G02 = vfmaq_laneq_f64(G02, z2, z0, 0);
            G10 = vfmaq_laneq_f64(G10, z0, z0, 1);
            G11 = vfmaq_laneq_f64(G11, z1, z0, 1);
            G12 = vfmaq_laneq_f64(G12, z2, z0, 1);
            G21 = vfmaq_laneq_f64(G21, z1, z1, 0);
            G22 = vfmaq_laneq_f64(G22, z2, z1, 0);
            G31 = vfmaq_laneq_f64(G31, z1, z1, 1);
            G32 = vfmaq_laneq_f64(G32, z2, z1, 1);
            G42 = vfmaq_laneq_f64(G42, z2, z2, 0);
            G52 = vfmaq_laneq_f64(G52, z2, z2, 1);
        }
    }

    double G[P_REG * P_REG];
    double g[P_REG];
    vst1q_f64(&G[0 * P_REG + 0], G00); vst1q_f64(&G[0 * P_REG + 2], G01); vst1q_f64(&G[0 * P_REG + 4], G02);
    vst1q_f64(&G[1 * P_REG + 0], G10); vst1q_f64(&G[1 * P_REG + 2], G11); vst1q_f64(&G[1 * P_REG + 4], G12);
    vst1q_f64(&G[2 * P_REG + 0], vtrn1q_f64(G01, G11)); vst1q_f64(&G[2 * P_REG + 2], G21); vst1q_f64(&G[2 * P_REG + 4], G22);
    vst1q_f64(&G[3 * P_REG + 0], vtrn2q_f64(G01, G11)); vst1q_f64(&G[3 * P_REG + 2], G31); vst1q_f64(&G[3 * P_REG + 4], G32);
    vst1q_f64(&G[4 * P_REG + 0], vtrn1q_f64(G02, G12)); vst1q_f64(&G[4 * P_REG + 2], vtrn1q_f64(G22, G32)); vst1q_f64(&G[4 * P_REG + 4], G42);
    vst1q_f64(&G[5 * P_REG + 0], vtrn2q_f64(G02, G12)); vst1q_f64(&G[5 * P_REG + 2], vtrn2q_f64(G22, G32)); vst1q_f64(&G[5 * P_REG + 4], G52);
    vst1q_f64(&g[0], g0);
    vst1q_f64(&g[2], g1);
    vst1q_f64(&g[4], g2);

    double G_inv[P_REG * P_REG];
    if (!cholesky_solve_inv6(G, g, theta_out, G_inv)) return 0;

    float64x2_t th0 = vld1q_f64(&theta_out[0]);
    float64x2_t th1 = vld1q_f64(&theta_out[2]);
    float64x2_t th2 = vld1q_f64(&theta_out[4]);

    double M_bank[P_REG * P_REG];
    memset(M_bank, 0, sizeof(M_bank));
    memset(H_time, 0, (size_t)n_quarters * P_REG * sizeof(double));
    double rss = 0.0;

    for (uint64_t b = 0; b < n_banks; b++) {
        uint64_t s = bank_start[b];
        uint64_t end = s + bank_count[b];
        double my = saved_means[b].my;
        float64x2_t m0 = vld1q_f64(&saved_means[b].mz[0]);
        float64x2_t m1 = vld1q_f64(&saved_means[b].mz[2]);
        float64x2_t m2 = vld1q_f64(&saved_means[b].mz[4]);

        float64x2_t dotm = vfmaq_f64(vfmaq_f64(vmulq_f64(m0, th0), m1, th1), m2, th2);
        alpha_out[b] = my - vaddvq_f64(dotm);

        float64x2_t sb0 = vdupq_n_f64(0.0), sb1 = vdupq_n_f64(0.0), sb2 = vdupq_n_f64(0.0);
        for (uint64_t r = s; r < end; r++) {
            double yt = y[r] - my;
            float64x2_t z0 = vsubq_f64((float64x2_t){y_lag[r], x0[r]}, m0);
            float64x2_t z1 = vsubq_f64((float64x2_t){x1[r], x2[r]}, m1);
            float64x2_t z2 = vsubq_f64((float64x2_t){x3[r], x4[r]}, m2);
            float64x2_t dp = vfmaq_f64(vfmaq_f64(vmulq_f64(z0, th0), z1, th1), z2, th2);
            double e = yt - vaddvq_f64(dp);
            rss += e * e;

            float64x2_t ve = vdupq_n_f64(e);
            float64x2_t sc0 = vmulq_f64(z0, ve);
            float64x2_t sc1 = vmulq_f64(z1, ve);
            float64x2_t sc2 = vmulq_f64(z2, ve);
            sb0 = vaddq_f64(sb0, sc0);
            sb1 = vaddq_f64(sb1, sc1);
            sb2 = vaddq_f64(sb2, sc2);

            double *ht = H_time + obs_time_id[r] * P_REG;
            vst1q_f64(ht + 0, vaddq_f64(vld1q_f64(ht + 0), sc0));
            vst1q_f64(ht + 2, vaddq_f64(vld1q_f64(ht + 2), sc1));
            vst1q_f64(ht + 4, vaddq_f64(vld1q_f64(ht + 4), sc2));
        }

        double sbs[6];
        vst1q_f64(&sbs[0], sb0);
        vst1q_f64(&sbs[2], sb1);
        vst1q_f64(&sbs[4], sb2);
        for (int i = 0; i < P_REG; i++) {
            float64x2_t vsi = vdupq_n_f64(sbs[i]);
            vst1q_f64(&M_bank[i * P_REG + 0], vfmaq_f64(vld1q_f64(&M_bank[i * P_REG + 0]), vsi, sb0));
            vst1q_f64(&M_bank[i * P_REG + 2], vfmaq_f64(vld1q_f64(&M_bank[i * P_REG + 2]), vsi, sb1));
            vst1q_f64(&M_bank[i * P_REG + 4], vfmaq_f64(vld1q_f64(&M_bank[i * P_REG + 4]), vsi, sb2));
        }
    }

    *r2_out = (tss > 0.0) ? (1.0 - rss / tss) : 0.0;
    double dof = (double)(n_obs - n_banks - P_REG);
    double c_bank = ((double)n_banks / (double)(n_banks - 1)) * ((double)(n_obs - 1) / dof);
    sandwich_se6(G_inv, M_bank, c_bank, se_bank_out);

    double M_dk[P_REG * P_REG];
    memset(M_dk, 0, sizeof(M_dk));
    for (uint32_t t = 0; t < n_quarters; t++) {
        const double *ht = H_time + (size_t)t * P_REG;
        float64x2_t h0 = vld1q_f64(ht + 0), h1 = vld1q_f64(ht + 2), h2 = vld1q_f64(ht + 4);
        for (int i = 0; i < P_REG; i++) {
            float64x2_t vhi = vdupq_n_f64(ht[i]);
            vst1q_f64(&M_dk[i * P_REG + 0], vfmaq_f64(vld1q_f64(&M_dk[i * P_REG + 0]), vhi, h0));
            vst1q_f64(&M_dk[i * P_REG + 2], vfmaq_f64(vld1q_f64(&M_dk[i * P_REG + 2]), vhi, h1));
            vst1q_f64(&M_dk[i * P_REG + 4], vfmaq_f64(vld1q_f64(&M_dk[i * P_REG + 4]), vhi, h2));
        }
    }
    for (uint32_t lag = 1; lag <= dk_lag && lag < n_quarters; lag++) {
        double wt = 1.0 - (double)lag / (double)(dk_lag + 1u);
        for (uint32_t t = lag; t < n_quarters; t++) {
            const double *ht = H_time + (size_t)t * P_REG;
            const double *hl = H_time + (size_t)(t - lag) * P_REG;
            float64x2_t h0 = vld1q_f64(ht + 0), h1 = vld1q_f64(ht + 2), h2 = vld1q_f64(ht + 4);
            float64x2_t l0 = vld1q_f64(hl + 0), l1 = vld1q_f64(hl + 2), l2 = vld1q_f64(hl + 4);
            for (int i = 0; i < P_REG; i++) {
                float64x2_t wh = vdupq_n_f64(wt * ht[i]);
                float64x2_t wl = vdupq_n_f64(wt * hl[i]);
                float64x2_t r0 = vfmaq_f64(vfmaq_f64(vld1q_f64(&M_dk[i * P_REG + 0]), wh, l0), wl, h0);
                float64x2_t r1 = vfmaq_f64(vfmaq_f64(vld1q_f64(&M_dk[i * P_REG + 2]), wh, l1), wl, h1);
                float64x2_t r2 = vfmaq_f64(vfmaq_f64(vld1q_f64(&M_dk[i * P_REG + 4]), wh, l2), wl, h2);
                vst1q_f64(&M_dk[i * P_REG + 0], r0);
                vst1q_f64(&M_dk[i * P_REG + 2], r1);
                vst1q_f64(&M_dk[i * P_REG + 4], r2);
            }
        }
    }
    double c_dk = (double)n_obs / dof;
    sandwich_se6(G_inv, M_dk, c_dk, se_dk_out);
    return 1;
}

static void run_9q_deterministic_neon(
    uint64_t n_banks,
    const double macro[HORIZON_Q * N_MACRO],
    const double nco_theta[P_REG],
    const double ppnr_theta[P_REG],
    const double *alpha_nco,
    const double *alpha_ppnr,
    const double *asset,
    const double *loans,
    const double *rwa,
    const double *inv_rwa,
    const double *cap0,
    const double *cet1_0,
    const double *nco_0,
    const double *ppnr_0,
    double tax_rate,
    double reserve_build_k,
    double thresh_min,
    double thresh_buf,
    double inv_total_rwa,
    double inv_nb,
    double *out_cum_nco,
    double *out_cum_prov,
    double *out_cum_ppnr,
    double *out_cet1_end,
    double *out_cet1_min,
    double *out_scb_proxy,
    double *out_sys_cet1_min,
    double *out_sys_cum_nco,
    double *out_sys_cum_ppnr,
    double *out_wavg_bank_cet1_min,
    double *out_sys_cet1_end,
    double out_sys_cet1_path[HORIZON_Q],
    double *out_b45_share,
    double *out_b70_share
) {
    double m_nco[HORIZON_Q], m_ppnr[HORIZON_Q];
    for (int q = 0; q < HORIZON_Q; q++) {
        const double *xq = macro + q * N_MACRO;
        double sn = 0.0, sp = 0.0;
        for (int k = 0; k < N_MACRO; k++) {
            sn += xq[k] * nco_theta[k + 1];
            sp += xq[k] * ppnr_theta[k + 1];
        }
        m_nco[q] = sn;
        m_ppnr[q] = sp;
    }

    float64x2_t vrho_n = vdupq_n_f64(nco_theta[0]);
    float64x2_t vrho_p = vdupq_n_f64(ppnr_theta[0]);
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vone = vdupq_n_f64(1.0);
    float64x2_t vomt = vdupq_n_f64(1.0 - tax_rate);
    float64x2_t vresk = vdupq_n_f64(reserve_build_k);
    float64x2_t vtmin = vdupq_n_f64(thresh_min);
    float64x2_t vtbuf = vdupq_n_f64(thresh_buf);

    float64x2_t vsys_cap[HORIZON_Q];
    for (int q = 0; q < HORIZON_Q; q++) vsys_cap[q] = vzero;
    float64x2_t vsys_min = vzero, vsys_nco = vzero, vsys_ppnr = vzero;
    float64x2_t vcnt45 = vzero, vcnt70 = vzero;

    uint64_t b = 0;
    for (; b + 1 < n_banks; b += 2) {
        float64x2_t va = vld1q_f64(asset + b);
        float64x2_t vl = vld1q_f64(loans + b);
        float64x2_t vr = vld1q_f64(rwa + b);
        float64x2_t vinvr = vld1q_f64(inv_rwa + b);
        float64x2_t vc0 = vld1q_f64(cet1_0 + b);
        float64x2_t vrn = vld1q_f64(nco_0 + b);
        float64x2_t vrp = vld1q_f64(ppnr_0 + b);
        float64x2_t van = vld1q_f64(alpha_nco + b);
        float64x2_t vap = vld1q_f64(alpha_ppnr + b);
        float64x2_t vcap = vld1q_f64(cap0 + b);
        float64x2_t vcmin = vc0;
        float64x2_t vcn = vzero, vcpv = vzero, vcpp = vzero;

        for (int q = 0; q < HORIZON_Q; q++) {
            float64x2_t vrn_next = vmaxq_f64(vzero, vaddq_f64(vfmaq_f64(van, vrho_n, vrn), vdupq_n_f64(m_nco[q])));
            float64x2_t vrp_next = vaddq_f64(vfmaq_f64(vap, vrho_p, vrp), vdupq_n_f64(m_ppnr[q]));
            float64x2_t vnco_q = vmulq_f64(vrn_next, vl);
            float64x2_t vd_nco = vmaxq_f64(vzero, vsubq_f64(vrn_next, vrn));
            float64x2_t vprov_q = vfmaq_f64(vnco_q, vmulq_f64(vresk, vd_nco), vl);
            float64x2_t vppnr_q = vmulq_f64(vrp_next, va);

            float64x2_t vpretax = vsubq_f64(vppnr_q, vprov_q);
            uint64x2_t pos_mask = vcgtq_f64(vpretax, vzero);
            float64x2_t vnet = vbslq_f64(pos_mask, vmulq_f64(vomt, vpretax), vpretax);

            vcap = vaddq_f64(vcap, vnet);
            vsys_cap[q] = vaddq_f64(vsys_cap[q], vcap);
            float64x2_t vcet1_q = vmulq_f64(vcap, vinvr);
            vcmin = vminq_f64(vcmin, vcet1_q);

            vcn = vaddq_f64(vcn, vnco_q);
            vcpv = vaddq_f64(vcpv, vprov_q);
            vcpp = vaddq_f64(vcpp, vppnr_q);
            vrn = vrn_next;
            vrp = vrp_next;
        }

        float64x2_t vcend = vmulq_f64(vcap, vinvr);
        float64x2_t vscb = vmaxq_f64(vzero, vsubq_f64(vc0, vcmin));
        vst1q_f64(out_cum_nco + b, vcn);
        vst1q_f64(out_cum_prov + b, vcpv);
        vst1q_f64(out_cum_ppnr + b, vcpp);
        vst1q_f64(out_cet1_end + b, vcend);
        vst1q_f64(out_cet1_min + b, vcmin);
        vst1q_f64(out_scb_proxy + b, vscb);

        vsys_min = vfmaq_f64(vsys_min, vcmin, vr);
        vsys_nco = vaddq_f64(vsys_nco, vcn);
        vsys_ppnr = vaddq_f64(vsys_ppnr, vcpp);
        vcnt45 = vaddq_f64(vcnt45, vbslq_f64(vcltq_f64(vcmin, vtmin), vone, vzero));
        vcnt70 = vaddq_f64(vcnt70, vbslq_f64(vcltq_f64(vcmin, vtbuf), vone, vzero));
    }

    double sys_cap[HORIZON_Q];
    for (int q = 0; q < HORIZON_Q; q++) sys_cap[q] = vaddvq_f64(vsys_cap[q]);
    double sys_min_num = vaddvq_f64(vsys_min);
    double sys_nco = vaddvq_f64(vsys_nco);
    double sys_ppnr = vaddvq_f64(vsys_ppnr);
    double cnt45 = vaddvq_f64(vcnt45);
    double cnt70 = vaddvq_f64(vcnt70);

    for (; b < n_banks; b++) {
        double a_b = asset[b], l_b = loans[b], r_b = rwa[b], inv_r = inv_rwa[b];
        double c0 = cet1_0[b], rn = nco_0[b], rp = ppnr_0[b];
        double an = alpha_nco[b], ap = alpha_ppnr[b];
        double cap = cap0[b], cmin = c0, cn = 0.0, cpv = 0.0, cpp = 0.0;
        for (int q = 0; q < HORIZON_Q; q++) {
            double rn_next = an + nco_theta[0] * rn + m_nco[q];
            if (rn_next < 0.0) rn_next = 0.0;
            double rp_next = ap + ppnr_theta[0] * rp + m_ppnr[q];
            double nco_q = rn_next * l_b;
            double d_nco = rn_next - rn;
            if (d_nco < 0.0) d_nco = 0.0;
            double prov_q = nco_q + reserve_build_k * d_nco * l_b;
            double ppnr_q = rp_next * a_b;
            double pretax = ppnr_q - prov_q;
            double net_inc = (pretax > 0.0) ? ((1.0 - tax_rate) * pretax) : pretax;
            cap += net_inc;
            sys_cap[q] += cap;
            double cet1_q = cap * inv_r;
            if (cet1_q < cmin) cmin = cet1_q;
            cn += nco_q;
            cpv += prov_q;
            cpp += ppnr_q;
            rn = rn_next;
            rp = rp_next;
        }
        double cend = cap * inv_r;
        double scb = (c0 > cmin) ? (c0 - cmin) : 0.0;
        out_cum_nco[b] = cn;
        out_cum_prov[b] = cpv;
        out_cum_ppnr[b] = cpp;
        out_cet1_end[b] = cend;
        out_cet1_min[b] = cmin;
        out_scb_proxy[b] = scb;
        sys_min_num += cmin * r_b;
        sys_nco += cn;
        sys_ppnr += cpp;
        if (cmin < thresh_min) cnt45 += 1.0;
        if (cmin < thresh_buf) cnt70 += 1.0;
    }

    double min_path = sys_cap[0] * inv_total_rwa;
    for (int q = 0; q < HORIZON_Q; q++) {
        double ratio = sys_cap[q] * inv_total_rwa;
        out_sys_cet1_path[q] = ratio;
        if (ratio < min_path) min_path = ratio;
    }

    *out_sys_cet1_min = min_path;
    *out_sys_cum_nco = sys_nco;
    *out_sys_cum_ppnr = sys_ppnr;
    *out_wavg_bank_cet1_min = sys_min_num * inv_total_rwa;
    *out_sys_cet1_end = out_sys_cet1_path[HORIZON_Q - 1];
    *out_b45_share = cnt45 * inv_nb;
    *out_b70_share = cnt70 * inv_nb;
}

static int handle_math_probe(
    const uint8_t *in_base,
    uint64_t in_size,
    const struct stat *st_in,
    const char *out_path
) {
    if (in_size < 64) return 4;
    uint64_t n = 0;
    memcpy(&n, in_base + 8, 8);
    if (n == 0 || n > MAX_PROBE) return 4;
    uint64_t expected = 64ull + n * 16ull;
    if (in_size != expected) return 4;

    const double *u_in = (const double *)(in_base + 64);
    const double *x_in = u_in + n;
    if (!check_finite_array(u_in, 2 * n)) return 5;
    for (uint64_t i = 0; i < n; i++) {
        if (!(u_in[i] > 0.0)) return 6;
        if (fabs(x_in[i]) > TRIG_MAX_ABS) return 6;
    }

    int out_fd = open(out_path, O_RDWR | O_CREAT, 0644);
    if (out_fd < 0) return 7;
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        return 7;
    }
    if (st_in->st_dev == st_out.st_dev && st_in->st_ino == st_out.st_ino) {
        close(out_fd);
        return 3;
    }

    uint64_t out_size = 64ull + n * 24ull;
    uint8_t *out_buf = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        close(out_fd);
        return 7;
    }

    double *log_out = (double *)(out_buf + 64);
    double *cos_out = log_out + n;
    double *sin_out = cos_out + n;

    uint64_t t0 = read_timer_ticks();
    uint64_t i = 0;
    for (; i + 1 < n; i += 2) {
        vst1q_f64(log_out + i, neon_vec_log(vld1q_f64(u_in + i)));
        float64x2_t vc, vs;
        neon_vec_sincos(vld1q_f64(x_in + i), &vc, &vs);
        vst1q_f64(cos_out + i, vc);
        vst1q_f64(sin_out + i, vs);
    }
    if (i < n) {
        float64x2_t vl = neon_vec_log(vdupq_n_f64(u_in[i]));
        float64x2_t vc, vs;
        neon_vec_sincos(vdupq_n_f64(x_in[i]), &vc, &vs);
        log_out[i] = vgetq_lane_f64(vl, 0);
        cos_out[i] = vgetq_lane_f64(vc, 0);
        sin_out[i] = vgetq_lane_f64(vs, 0);
    }
    uint64_t t1 = read_timer_ticks();

    if (!check_finite_array(log_out, 3 * n)) {
        munmap(out_buf, (size_t)out_size);
        close(out_fd);
        return 5;
    }

    uint32_t magic = MAGIC_PROBE, ver = VERSION;
    uint64_t ticks = t1 - t0, freq = read_timer_freq();
    memset(out_buf, 0, 64);
    memcpy(out_buf + 0, &magic, 4);
    memcpy(out_buf + 4, &ver, 4);
    memcpy(out_buf + 8, &n, 8);
    memcpy(out_buf + 16, &ticks, 8);
    memcpy(out_buf + 24, &freq, 8);

    if (ftruncate(out_fd, (off_t)out_size) != 0 || !write_exact_all(out_fd, out_buf, out_size)) {
        munmap(out_buf, (size_t)out_size);
        close(out_fd);
        return 7;
    }

    munmap(out_buf, (size_t)out_size);
    close(out_fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int in_fd = open(in_path, O_RDONLY);
    if (in_fd < 0) return 2;

    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) {
        close(in_fd);
        return 2;
    }
    if (st_in.st_size < 64 || (uint64_t)st_in.st_size > MAX_IN_BYTES) {
        close(in_fd);
        return 4;
    }
    uint64_t in_size = (uint64_t)st_in.st_size;

    uint8_t *in_base = mmap(NULL, (size_t)in_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (in_base == MAP_FAILED) {
        close(in_fd);
        return 2;
    }
    if (!read_exact_all(in_fd, in_base, in_size)) {
        munmap(in_base, (size_t)in_size);
        close(in_fd);
        return 2;
    }

    uint32_t magic = 0, version = 0;
    memcpy(&magic, in_base + 0, 4);
    memcpy(&version, in_base + 4, 4);
    if (version != VERSION) {
        munmap(in_base, (size_t)in_size);
        close(in_fd);
        return 4;
    }
    if (magic == MAGIC_PROBE) {
        int rc = handle_math_probe(in_base, in_size, &st_in, out_path);
        munmap(in_base, (size_t)in_size);
        close(in_fd);
        return rc;
    }
    if (magic != MAGIC_IN || in_size < sizeof(InHeader)) {
        munmap(in_base, (size_t)in_size);
        close(in_fd);
        return 4;
    }

    InHeader hdr;
    memcpy(&hdr, in_base, sizeof(hdr));
    if (hdr.n_banks < 2 || hdr.n_banks > MAX_BANKS) return 4;
    if (hdr.n_obs < 2 * hdr.n_banks || hdr.n_obs > MAX_OBS) return 4;
    if (hdr.n_obs <= hdr.n_banks + P_REG) return 4;
    if (hdr.n_quarters < 2 || hdr.n_quarters > MAX_QUARTERS) return 4;
    if (hdr.dk_lag > MAX_DK_LAG) return 4;
    if (hdr.n_mc < 1 || hdr.n_mc > MAX_MC) return 4;
    if (hdr.flags != 0 || hdr.reserved0 != 0) return 4;

    uint64_t expected_in = 128ull + 960ull + hdr.n_banks * 64ull + hdr.n_obs * 80ull;
    if (in_size != expected_in) return 4;

    if (!is_finite_f64_bits(hdr.tax_rate) ||
        !is_finite_f64_bits(hdr.reserve_build_k) ||
        !is_finite_f64_bits(hdr.cet1_thresh_min) ||
        !is_finite_f64_bits(hdr.cet1_thresh_buf)) {
        return 5;
    }

    const double *macro_block = (const double *)(in_base + 128);
    if (!check_finite_array(macro_block, 120)) return 5;
    const double *base_macro = macro_block;
    const double *sev_macro  = base_macro + 45;
    const double *phi_macro  = sev_macro + 45;
    const double *chol_macro = phi_macro + 5;

    const uint8_t *bank_ptr = in_base + 128 + 960;
    const double *asset  = (const double *)bank_ptr;
    const double *loans  = asset + hdr.n_banks;
    const double *rwa    = loans + hdr.n_banks;
    const double *cet1_0 = rwa + hdr.n_banks;
    const double *nco_0  = cet1_0 + hdr.n_banks;
    const double *ppnr_0 = nco_0 + hdr.n_banks;
    const uint64_t *bank_start = (const uint64_t *)(ppnr_0 + hdr.n_banks);
    const uint64_t *bank_count = bank_start + hdr.n_banks;
    if (!check_finite_array(asset, 6 * hdr.n_banks)) return 5;

    const uint8_t *panel_ptr = bank_ptr + hdr.n_banks * 64ull;
    const double *y_nco     = (const double *)panel_ptr;
    const double *y_nco_lag = y_nco + hdr.n_obs;
    const double *y_ppnr    = y_nco_lag + hdr.n_obs;
    const double *y_ppnr_lag= y_ppnr + hdr.n_obs;
    const double *x0_unemp  = y_ppnr_lag + hdr.n_obs;
    const double *x1_gdp    = x0_unemp + hdr.n_obs;
    const double *x2_bbb    = x1_gdp + hdr.n_obs;
    const double *x3_slope  = x2_bbb + hdr.n_obs;
    const double *x4_hpi    = x3_slope + hdr.n_obs;
    const uint64_t *obs_time_id = (const uint64_t *)(x4_hpi + hdr.n_obs);
    if (!check_finite_array(y_nco, 9 * hdr.n_obs)) return 5;

    if (hdr.tax_rate < 0.0 || hdr.tax_rate > 0.5) return 6;
    if (hdr.reserve_build_k < 0.0 || hdr.reserve_build_k > 12.0) return 6;
    if (!(hdr.cet1_thresh_min > 0.0 && hdr.cet1_thresh_min < 0.5)) return 6;
    if (!(hdr.cet1_thresh_buf > 0.0 && hdr.cet1_thresh_buf < 0.5)) return 6;
    for (int k = 0; k < N_MACRO; k++) {
        if (phi_macro[k] < 0.0 || phi_macro[k] > 0.99) return 6;
    }

    uint64_t cursor = 0;
    double total_rwa = 0.0;
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        if (!(asset[b] > 0.0 && loans[b] > 0.0 && rwa[b] > 0.0)) return 6;
        if (!(cet1_0[b] > 0.0 && cet1_0[b] < 1.0)) return 6;
        if (nco_0[b] < -0.1 || nco_0[b] > 0.5) return 6;
        if (ppnr_0[b] < -0.2 || ppnr_0[b] > 0.2) return 6;
        if (bank_start[b] != cursor || bank_count[b] < 2) return 6;
        if (bank_count[b] > hdr.n_obs - cursor) return 6;
        cursor += bank_count[b];
        total_rwa += rwa[b];
    }
    if (cursor != hdr.n_obs) return 6;
    if (!is_finite_f64_bits(total_rwa) || !(total_rwa > 0.0)) return 5;
    for (uint64_t r = 0; r < hdr.n_obs; r++) {
        if (obs_time_id[r] >= (uint64_t)hdr.n_quarters) return 6;
    }

    int out_fd = open(out_path, O_RDWR | O_CREAT, 0644);
    if (out_fd < 0) return 7;
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        return 7;
    }
    if (st_in.st_dev == st_out.st_dev && st_in.st_ino == st_out.st_ino) {
        close(out_fd);
        return 3;
    }

    uint64_t out_size = 128ull + 496ull + 144ull * hdr.n_banks + 40ull * hdr.n_mc;
    uint8_t *out_base = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_base == MAP_FAILED) {
        close(out_fd);
        return 7;
    }

    size_t ht_bytes = (size_t)hdr.n_quarters * P_REG * sizeof(double);
    size_t nb_aligned16 = ((size_t)hdr.n_banks * sizeof(double) + 15u) & ~15u;
    size_t means_bytes = (size_t)hdr.n_banks * sizeof(BankMeans);
    size_t bhot_bytes = (size_t)hdr.n_banks * sizeof(BankHot);
    size_t ahot_bytes = (size_t)hdr.n_banks * sizeof(McAccHot);
    size_t scratch_bytes = ht_bytes + 2u * nb_aligned16 + means_bytes + bhot_bytes + ahot_bytes;
    uint8_t *scratch = mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 7;
    }
    double * restrict H_time      = (double *)scratch;
    double * restrict inv_rwa     = (double *)(scratch + ht_bytes);
    double * restrict cap0        = (double *)(scratch + ht_bytes + nb_aligned16);
    BankMeans * restrict saved_means = (BankMeans *)(scratch + ht_bytes + 2u * nb_aligned16);
    BankHot * restrict bank_hot   = (BankHot *)((uint8_t *)saved_means + means_bytes);
    McAccHot * restrict mc_acc_hot = (McAccHot *)((uint8_t *)bank_hot + bhot_bytes);

    double *p = (double *)(out_base + 128);
    double *nco_theta    = p; p += 6;
    double *nco_se_bank  = p; p += 6;
    double *nco_se_dk    = p; p += 6;
    double *ppnr_theta   = p; p += 6;
    double *ppnr_se_bank = p; p += 6;
    double *ppnr_se_dk   = p; p += 6;
    double *base_sys_sum = p; p += 4;
    double *sev_sys_sum  = p; p += 4;
    double *base_sys_path = p; p += HORIZON_Q;
    double *sev_sys_path  = p; p += HORIZON_Q;

    double *alpha_nco     = p; p += hdr.n_banks;
    double *alpha_ppnr    = p; p += hdr.n_banks;
    double *base_cum_nco  = p; p += hdr.n_banks;
    double *base_cum_prov = p; p += hdr.n_banks;
    double *base_cum_ppnr = p; p += hdr.n_banks;
    double *base_cet1_end = p; p += hdr.n_banks;
    double *base_cet1_min = p; p += hdr.n_banks;
    double *base_scb      = p; p += hdr.n_banks;
    double *sev_cum_nco   = p; p += hdr.n_banks;
    double *sev_cum_prov  = p; p += hdr.n_banks;
    double *sev_cum_ppnr  = p; p += hdr.n_banks;
    double *sev_cet1_end  = p; p += hdr.n_banks;
    double *sev_cet1_min  = p; p += hdr.n_banks;
    double *sev_scb       = p; p += hdr.n_banks;
    double *mc_b_mean     = p; p += hdr.n_banks;
    double *mc_b_worst    = p; p += hdr.n_banks;
    double *mc_b_b45      = p; p += hdr.n_banks;
    double *mc_b_b70      = p; p += hdr.n_banks;

    double *mc_sys_min    = p; p += hdr.n_mc;
    double *mc_sys_nco    = p; p += hdr.n_mc;
    double *mc_sys_ppnr   = p; p += hdr.n_mc;
    double *mc_b45_share  = p; p += hdr.n_mc;
    double *mc_b70_share  = p; p += hdr.n_mc;
    (void)p;

    uint64_t t_start = read_timer_ticks();

    /* Identical precompute inside timer: inv_rwa, cap0, inv_total_rwa, inv_nb */
    double inv_total_rwa = 1.0 / total_rwa;
    double inv_nb = 1.0 / (double)hdr.n_banks;
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        inv_rwa[b] = 1.0 / rwa[b];
        cap0[b] = cet1_0[b] * rwa[b];
    }

    double nco_r2 = 0.0, ppnr_r2 = 0.0;
    if (!estimate_panel_fe_neon(
            hdr.n_banks, hdr.n_obs, hdr.n_quarters, hdr.dk_lag,
            bank_start, bank_count, obs_time_id,
            y_nco, y_nco_lag, x0_unemp, x1_gdp, x2_bbb, x3_slope, x4_hpi,
            H_time, saved_means, nco_theta, nco_se_bank, nco_se_dk, alpha_nco, &nco_r2)) {
        munmap(scratch, scratch_bytes);
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 6;
    }
    if (!estimate_panel_fe_neon(
            hdr.n_banks, hdr.n_obs, hdr.n_quarters, hdr.dk_lag,
            bank_start, bank_count, obs_time_id,
            y_ppnr, y_ppnr_lag, x0_unemp, x1_gdp, x2_bbb, x3_slope, x4_hpi,
            H_time, saved_means, ppnr_theta, ppnr_se_bank, ppnr_se_dk, alpha_ppnr, &ppnr_r2)) {
        munmap(scratch, scratch_bytes);
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 6;
    }
    uint64_t t_s1 = read_timer_ticks();

    double base_sys_min = 0.0, base_b45 = 0.0, base_b70 = 0.0;
    double sev_sys_min = 0.0, sev_b45 = 0.0, sev_b70 = 0.0;
    run_9q_deterministic_neon(
        hdr.n_banks, base_macro, nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        asset, loans, rwa, inv_rwa, cap0, cet1_0, nco_0, ppnr_0,
        hdr.tax_rate, hdr.reserve_build_k, hdr.cet1_thresh_min, hdr.cet1_thresh_buf,
        inv_total_rwa, inv_nb,
        base_cum_nco, base_cum_prov, base_cum_ppnr, base_cet1_end, base_cet1_min, base_scb,
        &base_sys_min, &base_sys_sum[0], &base_sys_sum[1], &base_sys_sum[2], &base_sys_sum[3],
        base_sys_path, &base_b45, &base_b70
    );
    run_9q_deterministic_neon(
        hdr.n_banks, sev_macro, nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        asset, loans, rwa, inv_rwa, cap0, cet1_0, nco_0, ppnr_0,
        hdr.tax_rate, hdr.reserve_build_k, hdr.cet1_thresh_min, hdr.cet1_thresh_buf,
        inv_total_rwa, inv_nb,
        sev_cum_nco, sev_cum_prov, sev_cum_ppnr, sev_cet1_end, sev_cet1_min, sev_scb,
        &sev_sys_min, &sev_sys_sum[0], &sev_sys_sum[1], &sev_sys_sum[2], &sev_sys_sum[3],
        sev_sys_path, &sev_b45, &sev_b70
    );
    uint64_t t_s2 = read_timer_ticks();

    /* Stage 3: Matched 2-scenario-wide NEON Monte Carlo Stress Fan (exact match to dist/stressbank_arm64!) */
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        bank_hot[b].asset      = asset[b];
        bank_hot[b].loans      = loans[b];
        bank_hot[b].inv_rwa    = inv_rwa[b];
        bank_hot[b].cet1_0     = cet1_0[b];
        bank_hot[b].nco_0      = nco_0[b];
        bank_hot[b].ppnr_0     = ppnr_0[b];
        bank_hot[b].alpha_nco  = alpha_nco[b];
        bank_hot[b].alpha_ppnr = alpha_ppnr[b];
        bank_hot[b].cap0       = cap0[b];
        bank_hot[b].pad        = 0.0;
        mc_acc_hot[b].mean     = 0.0;
        mc_acc_hot[b].worst    = 1e30;
        mc_acc_hot[b].b45      = 0.0;
        mc_acc_hot[b].b70      = 0.0;
    }

    uint64_t rng_state = hdr.mc_seed;
    const float64x2_t vrho_n = vdupq_n_f64(nco_theta[0]);
    const float64x2_t vrho_p = vdupq_n_f64(ppnr_theta[0]);
    const float64x2_t vzero = vdupq_n_f64(0.0);
    const float64x2_t vone = vdupq_n_f64(1.0);
    const float64x2_t vomt = vdupq_n_f64(1.0 - hdr.tax_rate);
    const float64x2_t vresk = vdupq_n_f64(hdr.reserve_build_k);
    const float64x2_t vtmin = vdupq_n_f64(hdr.cet1_thresh_min);
    const float64x2_t vtbuf = vdupq_n_f64(hdr.cet1_thresh_buf);
    const float64x2_t vneg2 = vdupq_n_f64(-2.0);
    const float64x2_t vtwopi = vdupq_n_f64(TWO_PI);
    const float64x2_t vunemp_flr = vdupq_n_f64(MC_UNEMP_FLOOR);
    const float64x2_t vbbb_flr = vdupq_n_f64(MC_BBB_FLOOR);
    const float64x2_t vinv_trwa = vdupq_n_f64(inv_total_rwa);
    const float64x2_t vinv_nb = vdupq_n_f64(inv_nb);

    uint64_t m = 0;
    for (; m + 1 < hdr.n_mc; m += 2) {
        /* 2A: Generate 54 (u1, u2) pairs (27 for m, 27 for m+1, exact SplitMix64 order) */
        double u1_buf[54], u2_buf[54], zc_buf[54], zs_buf[54];
        for (int p_i = 0; p_i < 54; p_i++) {
            u1_buf[p_i] = u01_from_u64(splitmix64_next(&rng_state));
            u2_buf[p_i] = u01_from_u64(splitmix64_next(&rng_state));
        }

        /* 2B: 27 full 2-wide NEON Estrin Box-Muller calls (zero wasted lanes!) */
        for (int p_i = 0; p_i < 54; p_i += 2) {
            float64x2_t vrad = vsqrtq_f64(vmulq_f64(vneg2, neon_vec_log(vld1q_f64(&u1_buf[p_i]))));
            float64x2_t vc, vs;
            neon_vec_sincos(vmulq_f64(vtwopi, vld1q_f64(&u2_buf[p_i])), &vc, &vs);
            vst1q_f64(&zc_buf[p_i], vmulq_f64(vrad, vc));
            vst1q_f64(&zs_buf[p_i], vmulq_f64(vrad, vs));
        }

        /* 2C: 2-wide NEON 5x5 Cholesky AR(1) macro recursion (lane 0 = m, lane 1 = m+1) */
        float64x2_t eta0 = vzero, eta1 = vzero, eta2 = vzero, eta3 = vzero, eta4 = vzero;
        float64x2_t m_nco[HORIZON_Q], m_ppnr[HORIZON_Q];
        for (int q = 0; q < HORIZON_Q; q++) {
            int po = q * 3;
            float64x2_t z0 = {zc_buf[po + 0], zc_buf[27 + po + 0]};
            float64x2_t z1 = {zs_buf[po + 0], zs_buf[27 + po + 0]};
            float64x2_t z2 = {zc_buf[po + 1], zc_buf[27 + po + 1]};
            float64x2_t z3 = {zs_buf[po + 1], zs_buf[27 + po + 1]};
            float64x2_t z4 = {zc_buf[po + 2], zc_buf[27 + po + 2]};

            eta0 = vfmaq_f64(vmulq_f64(eta0, vdupq_n_f64(phi_macro[0])), vdupq_n_f64(chol_macro[0]), z0);
            eta1 = vfmaq_f64(vmulq_f64(eta1, vdupq_n_f64(phi_macro[1])), vdupq_n_f64(chol_macro[5]), z0);
            eta1 = vfmaq_f64(eta1, vdupq_n_f64(chol_macro[6]), z1);
            eta2 = vfmaq_f64(vmulq_f64(eta2, vdupq_n_f64(phi_macro[2])), vdupq_n_f64(chol_macro[10]), z0);
            eta2 = vfmaq_f64(eta2, vdupq_n_f64(chol_macro[11]), z1);
            eta2 = vfmaq_f64(eta2, vdupq_n_f64(chol_macro[12]), z2);
            eta3 = vfmaq_f64(vmulq_f64(eta3, vdupq_n_f64(phi_macro[3])), vdupq_n_f64(chol_macro[15]), z0);
            eta3 = vfmaq_f64(eta3, vdupq_n_f64(chol_macro[16]), z1);
            eta3 = vfmaq_f64(eta3, vdupq_n_f64(chol_macro[17]), z2);
            eta3 = vfmaq_f64(eta3, vdupq_n_f64(chol_macro[18]), z3);
            eta4 = vfmaq_f64(vmulq_f64(eta4, vdupq_n_f64(phi_macro[4])), vdupq_n_f64(chol_macro[20]), z0);
            eta4 = vfmaq_f64(eta4, vdupq_n_f64(chol_macro[21]), z1);
            eta4 = vfmaq_f64(eta4, vdupq_n_f64(chol_macro[22]), z2);
            eta4 = vfmaq_f64(eta4, vdupq_n_f64(chol_macro[23]), z3);
            eta4 = vfmaq_f64(eta4, vdupq_n_f64(chol_macro[24]), z4);

            const double *bq = base_macro + q * N_MACRO;
            float64x2_t xq0 = vmaxq_f64(vaddq_f64(vdupq_n_f64(bq[0]), eta0), vunemp_flr);
            float64x2_t xq1 = vaddq_f64(vdupq_n_f64(bq[1]), eta1);
            float64x2_t xq2 = vmaxq_f64(vaddq_f64(vdupq_n_f64(bq[2]), eta2), vbbb_flr);
            float64x2_t xq3 = vaddq_f64(vdupq_n_f64(bq[3]), eta3);
            float64x2_t xq4 = vaddq_f64(vdupq_n_f64(bq[4]), eta4);

            float64x2_t sn = vmulq_f64(xq0, vdupq_n_f64(nco_theta[1]));
            sn = vfmaq_f64(sn, xq1, vdupq_n_f64(nco_theta[2]));
            sn = vfmaq_f64(sn, xq2, vdupq_n_f64(nco_theta[3]));
            sn = vfmaq_f64(sn, xq3, vdupq_n_f64(nco_theta[4]));
            sn = vfmaq_f64(sn, xq4, vdupq_n_f64(nco_theta[5]));

            float64x2_t sp = vmulq_f64(xq0, vdupq_n_f64(ppnr_theta[1]));
            sp = vfmaq_f64(sp, xq1, vdupq_n_f64(ppnr_theta[2]));
            sp = vfmaq_f64(sp, xq2, vdupq_n_f64(ppnr_theta[3]));
            sp = vfmaq_f64(sp, xq3, vdupq_n_f64(ppnr_theta[4]));
            sp = vfmaq_f64(sp, xq4, vdupq_n_f64(ppnr_theta[5]));

            m_nco[q] = sn;
            m_ppnr[q] = sp;
        }

        /* 2D: Register-pinned syscap[0..8] + factored 9Q bridge over L1 bank_hot */
        float64x2_t sc0 = vzero, sc1 = vzero, sc2 = vzero, sc3 = vzero, sc4 = vzero;
        float64x2_t sc5 = vzero, sc6 = vzero, sc7 = vzero, sc8 = vzero;
        float64x2_t vsys_nco = vzero, vsys_ppnr = vzero;
        float64x2_t vcnt45 = vzero, vcnt70 = vzero;

        for (uint64_t b = 0; b < hdr.n_banks; b++) {
            const BankHot * restrict bh = &bank_hot[b];
            McAccHot * restrict ma = &mc_acc_hot[b];

            float64x2_t va = vdupq_n_f64(bh->asset);
            float64x2_t vl = vdupq_n_f64(bh->loans);
            float64x2_t van = vdupq_n_f64(bh->alpha_nco);
            float64x2_t vap = vdupq_n_f64(bh->alpha_ppnr);
            float64x2_t vrn = vdupq_n_f64(bh->nco_0);
            float64x2_t vrp = vdupq_n_f64(bh->ppnr_0);
            float64x2_t vcap = vdupq_n_f64(bh->cap0);
            float64x2_t vcap_min = vcap;
            float64x2_t vrn_sum = vzero;
            float64x2_t vrp_sum = vzero;

            #define STEP_Q(Q, SC_ACC) do { \
                float64x2_t vrn_next = vmaxq_f64(vzero, vfmaq_f64(vaddq_f64(m_nco[(Q)], van), vrho_n, vrn)); \
                float64x2_t vrp_next = vfmaq_f64(vaddq_f64(m_ppnr[(Q)], vap), vrho_p, vrp); \
                float64x2_t vd_nco = vmaxq_f64(vzero, vsubq_f64(vrn_next, vrn)); \
                vrn_sum = vaddq_f64(vrn_sum, vrn_next); \
                vrp_sum = vaddq_f64(vrp_sum, vrp_next); \
                float64x2_t vppnr_q = vmulq_f64(vrp_next, va); \
                float64x2_t vprov_r = vfmaq_f64(vrn_next, vd_nco, vresk); \
                float64x2_t vpretax = vfmsq_f64(vppnr_q, vprov_r, vl); \
                float64x2_t vnet = vbslq_f64(vcgtq_f64(vpretax, vzero), vmulq_f64(vpretax, vomt), vpretax); \
                vcap = vaddq_f64(vcap, vnet); \
                vcap_min = vminq_f64(vcap_min, vcap); \
                (SC_ACC) = vaddq_f64((SC_ACC), vcap); \
                vrn = vrn_next; \
                vrp = vrp_next; \
            } while (0)

            STEP_Q(0, sc0);
            STEP_Q(1, sc1);
            STEP_Q(2, sc2);
            STEP_Q(3, sc3);
            STEP_Q(4, sc4);
            STEP_Q(5, sc5);
            STEP_Q(6, sc6);
            STEP_Q(7, sc7);
            STEP_Q(8, sc8);
            #undef STEP_Q

            float64x2_t vcmin = vminq_f64(vmulq_f64(vcap_min, vdupq_n_f64(bh->inv_rwa)), vdupq_n_f64(bh->cet1_0));
            vsys_nco = vaddq_f64(vsys_nco, vmulq_f64(vrn_sum, vl));
            vsys_ppnr = vaddq_f64(vsys_ppnr, vmulq_f64(vrp_sum, va));

            ma->mean += vaddvq_f64(vcmin);
            double wmin = fmin(vgetq_lane_f64(vcmin, 0), vgetq_lane_f64(vcmin, 1));
            if (wmin < ma->worst) ma->worst = wmin;

            float64x2_t b45 = vbslq_f64(vcltq_f64(vcmin, vtmin), vone, vzero);
            float64x2_t b70 = vbslq_f64(vcltq_f64(vcmin, vtbuf), vone, vzero);
            vcnt45 = vaddq_f64(vcnt45, b45);
            vcnt70 = vaddq_f64(vcnt70, b70);
            ma->b45 += vaddvq_f64(b45);
            ma->b70 += vaddvq_f64(b70);
        }

        float64x2_t min01 = vminq_f64(sc0, sc1);
        float64x2_t min23 = vminq_f64(sc2, sc3);
        float64x2_t min45 = vminq_f64(sc4, sc5);
        float64x2_t min67 = vminq_f64(sc6, sc7);
        float64x2_t min_cap = vminq_f64(vminq_f64(vminq_f64(min01, min23), vminq_f64(min45, min67)), sc8);

        vst1q_f64(mc_sys_min + m, vmulq_f64(min_cap, vinv_trwa));
        vst1q_f64(mc_sys_nco + m, vsys_nco);
        vst1q_f64(mc_sys_ppnr + m, vsys_ppnr);
        vst1q_f64(mc_b45_share + m, vmulq_f64(vcnt45, vinv_nb));
        vst1q_f64(mc_b70_share + m, vmulq_f64(vcnt70, vinv_nb));
    }

    /* Clean 1-scenario tail if n_mc is odd */
    for (; m < hdr.n_mc; m++) {
        double eta[N_MACRO] = {0.0, 0.0, 0.0, 0.0, 0.0};
        double m_nco[HORIZON_Q], m_ppnr[HORIZON_Q];

        for (int q = 0; q < HORIZON_Q; q++) {
            double z[6];
            double u1_0 = u01_from_u64(splitmix64_next(&rng_state));
            double u2_0 = u01_from_u64(splitmix64_next(&rng_state));
            double u1_1 = u01_from_u64(splitmix64_next(&rng_state));
            double u2_1 = u01_from_u64(splitmix64_next(&rng_state));
            float64x2_t vu1 = {u1_0, u1_1};
            float64x2_t vu2 = {u2_0, u2_1};
            float64x2_t vrad = vsqrtq_f64(vmulq_f64(vneg2, neon_vec_log(vu1)));
            float64x2_t vc, vs;
            neon_vec_sincos(vmulq_f64(vtwopi, vu2), &vc, &vs);
            float64x2_t zc = vmulq_f64(vrad, vc);
            float64x2_t zs = vmulq_f64(vrad, vs);
            z[0] = vgetq_lane_f64(zc, 0);
            z[1] = vgetq_lane_f64(zs, 0);
            z[2] = vgetq_lane_f64(zc, 1);
            z[3] = vgetq_lane_f64(zs, 1);

            double u1_2 = u01_from_u64(splitmix64_next(&rng_state));
            double u2_2 = u01_from_u64(splitmix64_next(&rng_state));
            float64x2_t vrad2 = vsqrtq_f64(vmulq_f64(vneg2, neon_vec_log(vdupq_n_f64(u1_2))));
            neon_vec_sincos(vmulq_f64(vtwopi, vdupq_n_f64(u2_2)), &vc, &vs);
            z[4] = vgetq_lane_f64(vmulq_f64(vrad2, vc), 0);
            z[5] = vgetq_lane_f64(vmulq_f64(vrad2, vs), 0);

            double xq[N_MACRO];
            for (int k = 0; k < N_MACRO; k++) {
                double shock = 0.0;
                for (int j = 0; j <= k; j++) shock += chol_macro[k * N_MACRO + j] * z[j];
                eta[k] = phi_macro[k] * eta[k] + shock;
                xq[k] = base_macro[q * N_MACRO + k] + eta[k];
            }
            if (xq[0] < MC_UNEMP_FLOOR) xq[0] = MC_UNEMP_FLOOR;
            if (xq[2] < MC_BBB_FLOOR)   xq[2] = MC_BBB_FLOOR;
            double sn = 0.0, sp = 0.0;
            for (int k = 0; k < N_MACRO; k++) {
                sn += xq[k] * nco_theta[k + 1];
                sp += xq[k] * ppnr_theta[k + 1];
            }
            m_nco[q] = sn;
            m_ppnr[q] = sp;
        }

        double sys_cap[HORIZON_Q] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double sys_nco = 0.0, sys_ppnr = 0.0, cnt45 = 0.0, cnt70 = 0.0;
        double omt = 1.0 - hdr.tax_rate;
        for (uint64_t b = 0; b < hdr.n_banks; b++) {
            const BankHot * restrict bh = &bank_hot[b];
            McAccHot * restrict ma = &mc_acc_hot[b];
            double rn = bh->nco_0, rp = bh->ppnr_0;
            double cap = bh->cap0, cap_min = cap, rn_sum = 0.0, rp_sum = 0.0;
            for (int q = 0; q < HORIZON_Q; q++) {
                double rn_next = bh->alpha_nco + nco_theta[0] * rn + m_nco[q];
                if (rn_next < 0.0) rn_next = 0.0;
                double rp_next = bh->alpha_ppnr + ppnr_theta[0] * rp + m_ppnr[q];
                double d_nco = rn_next - rn;
                if (d_nco < 0.0) d_nco = 0.0;
                double prov_r = rn_next + hdr.reserve_build_k * d_nco;
                double pretax = rp_next * bh->asset - prov_r * bh->loans;
                double net_inc = (pretax > 0.0) ? (omt * pretax) : pretax;
                cap += net_inc;
                if (cap < cap_min) cap_min = cap;
                sys_cap[q] += cap;
                rn_sum += rn_next;
                rp_sum += rp_next;
                rn = rn_next;
                rp = rp_next;
            }
            double cmin = cap_min * bh->inv_rwa;
            if (bh->cet1_0 < cmin) cmin = bh->cet1_0;
            sys_nco += rn_sum * bh->loans;
            sys_ppnr += rp_sum * bh->asset;
            ma->mean += cmin;
            if (cmin < ma->worst) ma->worst = cmin;
            if (cmin < hdr.cet1_thresh_min) { cnt45 += 1.0; ma->b45 += 1.0; }
            if (cmin < hdr.cet1_thresh_buf) { cnt70 += 1.0; ma->b70 += 1.0; }
        }

        double min_cap = sys_cap[0];
        for (int q = 1; q < HORIZON_Q; q++) {
            if (sys_cap[q] < min_cap) min_cap = sys_cap[q];
        }
        mc_sys_min[m] = min_cap * inv_total_rwa;
        mc_sys_nco[m] = sys_nco;
        mc_sys_ppnr[m] = sys_ppnr;
        mc_b45_share[m] = cnt45 * inv_nb;
        mc_b70_share[m] = cnt70 * inv_nb;
    }

    double inv_mc = 1.0 / (double)hdr.n_mc;
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        mc_b_mean[b]  = mc_acc_hot[b].mean * inv_mc;
        mc_b_worst[b] = mc_acc_hot[b].worst;
        mc_b_b45[b]   = mc_acc_hot[b].b45 * inv_mc;
        mc_b_b70[b]   = mc_acc_hot[b].b70 * inv_mc;
    }

    uint64_t t_end = read_timer_ticks();

    if (!is_finite_f64_bits(nco_r2) ||
        !is_finite_f64_bits(ppnr_r2) ||
        !is_finite_f64_bits(base_sys_min) ||
        !is_finite_f64_bits(sev_sys_min) ||
        !is_finite_f64_bits(sev_b45) ||
        !is_finite_f64_bits(sev_b70) ||
        !check_finite_array((const double *)(out_base + 128), (out_size - 128ull) / 8ull)) {
        munmap(scratch, scratch_bytes);
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        munmap(in_base, (size_t)in_size);
        close(in_fd);
        return 5;
    }

    OutHeader oh;
    memset(&oh, 0, sizeof(oh));
    oh.magic = MAGIC_OUT;
    oh.version = VERSION;
    oh.n_banks = hdr.n_banks;
    oh.n_obs = hdr.n_obs;
    oh.n_mc = hdr.n_mc;
    oh.compute_ticks = t_end - t_start;
    oh.cntfrq_hz = read_timer_freq();
    oh.stage1_ticks = t_s1 - t_start;
    oh.stage2_ticks = t_s2 - t_s1;
    oh.stage3_ticks = t_end - t_s2;
    oh.nco_r2_within = nco_r2;
    oh.ppnr_r2_within = ppnr_r2;
    oh.base_sys_cet1_min = base_sys_min;
    oh.sev_sys_cet1_min = sev_sys_min;
    oh.sev_breach_45_share = sev_b45;
    oh.sev_breach_70_share = sev_b70;
    memcpy(out_base, &oh, sizeof(oh));

    if (ftruncate(out_fd, (off_t)out_size) != 0 || !write_exact_all(out_fd, out_base, out_size)) {
        munmap(scratch, scratch_bytes);
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        munmap(in_base, (size_t)in_size);
        close(in_fd);
        return 7;
    }

    munmap(scratch, scratch_bytes);
    munmap(out_base, (size_t)out_size);
    close(out_fd);
    munmap(in_base, (size_t)in_size);
    close(in_fd);
    return 0;
}
