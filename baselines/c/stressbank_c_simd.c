/*
 * Matched NEON-C SIMD baseline for deluair/stressbank-silicon.
 * Compile: clang -O3 -mcpu=native -Wall -Wextra -Werror \
 *          baselines/c/stressbank_c_simd.c -lm -o baselines/c/stressbank_c_simd
 *
 * Uses explicit ARM64 NEON float64x2_t intrinsics for Stage 1 within-bank
 * demeaning, normal equations, Driscoll-Kraay score outer products, and
 * Stage 2+3 2-bank-wide 9-quarter AR(1) capital bridge recursion.
 * Identical ABI, validation, TOCTOU-free opened-fd aliasing guard, and exit codes.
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

#define N_MACRO      5
#define P_REG        6
#define HORIZON_Q    9

#define MC_UNEMP_FLOOR 2.0
#define MC_BBB_FLOOR   0.2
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
                if (!(s > 1e-30)) return 0;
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

static int estimate_panel_fe_neon(
    uint64_t n_banks,
    uint64_t n_obs,
    uint32_t n_quarters,
    uint32_t dk_lag,
    const uint64_t *bank_start,
    const uint64_t *bank_count,
    const uint64_t *obs_time_id,
    const double *y,
    const double *y_lag,
    const double *x0,
    const double *x1,
    const double *x2,
    const double *x3,
    const double *x4,
    double *H_time,
    double theta_out[P_REG],
    double se_bank_out[P_REG],
    double se_dk_out[P_REG],
    double *alpha_out,
    double *r2_out
) {
    double G[P_REG * P_REG];
    double g[P_REG];
    memset(G, 0, sizeof(G));
    memset(g, 0, sizeof(g));
    double tss = 0.0;

    for (uint64_t b = 0; b < n_banks; b++) {
        uint64_t s = bank_start[b];
        uint64_t c = bank_count[b];
        double inv_c = 1.0 / (double)c;
        double my = 0.0;
        float64x2_t m0 = vdupq_n_f64(0.0), m1 = vdupq_n_f64(0.0), m2 = vdupq_n_f64(0.0);

        for (uint64_t r = s; r < s + c; r++) {
            my += y[r];
            float64x2_t z0 = {y_lag[r], x0[r]};
            float64x2_t z1 = {x1[r], x2[r]};
            float64x2_t z2 = {x3[r], x4[r]};
            m0 = vaddq_f64(m0, z0);
            m1 = vaddq_f64(m1, z1);
            m2 = vaddq_f64(m2, z2);
        }
        my *= inv_c;
        float64x2_t vinv = vdupq_n_f64(inv_c);
        m0 = vmulq_f64(m0, vinv);
        m1 = vmulq_f64(m1, vinv);
        m2 = vmulq_f64(m2, vinv);

        float64x2_t g0 = vld1q_f64(&g[0]), g1 = vld1q_f64(&g[2]), g2 = vld1q_f64(&g[4]);
        for (uint64_t r = s; r < s + c; r++) {
            double yt = y[r] - my;
            tss += yt * yt;
            float64x2_t z0 = vsubq_f64((float64x2_t){y_lag[r], x0[r]}, m0);
            float64x2_t z1 = vsubq_f64((float64x2_t){x1[r], x2[r]}, m1);
            float64x2_t z2 = vsubq_f64((float64x2_t){x3[r], x4[r]}, m2);
            float64x2_t vyt = vdupq_n_f64(yt);
            g0 = vfmaq_f64(g0, z0, vyt);
            g1 = vfmaq_f64(g1, z1, vyt);
            g2 = vfmaq_f64(g2, z2, vyt);

            double zs[6];
            vst1q_f64(&zs[0], z0);
            vst1q_f64(&zs[2], z1);
            vst1q_f64(&zs[4], z2);
            for (int i = 0; i < P_REG; i++) {
                float64x2_t vzi = vdupq_n_f64(zs[i]);
                vst1q_f64(&G[i * P_REG + 0], vfmaq_f64(vld1q_f64(&G[i * P_REG + 0]), vzi, z0));
                vst1q_f64(&G[i * P_REG + 2], vfmaq_f64(vld1q_f64(&G[i * P_REG + 2]), vzi, z1));
                vst1q_f64(&G[i * P_REG + 4], vfmaq_f64(vld1q_f64(&G[i * P_REG + 4]), vzi, z2));
            }
        }
        vst1q_f64(&g[0], g0);
        vst1q_f64(&g[2], g1);
        vst1q_f64(&g[4], g2);
    }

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
        uint64_t c = bank_count[b];
        double inv_c = 1.0 / (double)c;
        double my = 0.0;
        float64x2_t m0 = vdupq_n_f64(0.0), m1 = vdupq_n_f64(0.0), m2 = vdupq_n_f64(0.0);
        for (uint64_t r = s; r < s + c; r++) {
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

        float64x2_t dotm = vfmaq_f64(vfmaq_f64(vmulq_f64(m0, th0), m1, th1), m2, th2);
        alpha_out[b] = my - vaddvq_f64(dotm);

        float64x2_t sb0 = vdupq_n_f64(0.0), sb1 = vdupq_n_f64(0.0), sb2 = vdupq_n_f64(0.0);
        for (uint64_t r = s; r < s + c; r++) {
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
    const double *cet1_0,
    const double *nco_0,
    const double *ppnr_0,
    double tax_rate,
    double reserve_build_k,
    double thresh_min,
    double thresh_buf,
    double total_rwa,
    double *out_cum_nco,
    double *out_cum_prov,
    double *out_cum_ppnr,
    double *out_cet1_end,
    double *out_cet1_min,
    double *out_scb_proxy,
    double *out_sys_cet1_min,
    double *out_sys_cum_nco,
    double *out_sys_cum_ppnr,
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

    float64x2_t vsys_min = vzero, vsys_nco = vzero, vsys_ppnr = vzero;
    float64x2_t vcnt45 = vzero, vcnt70 = vzero;

    uint64_t b = 0;
    for (; b + 1 < n_banks; b += 2) {
        float64x2_t va = vld1q_f64(asset + b);
        float64x2_t vl = vld1q_f64(loans + b);
        float64x2_t vr = vld1q_f64(rwa + b);
        float64x2_t vinvr = vdivq_f64(vone, vr);
        float64x2_t vc0 = vld1q_f64(cet1_0 + b);
        float64x2_t vrn = vld1q_f64(nco_0 + b);
        float64x2_t vrp = vld1q_f64(ppnr_0 + b);
        float64x2_t van = vld1q_f64(alpha_nco + b);
        float64x2_t vap = vld1q_f64(alpha_ppnr + b);
        float64x2_t vcap = vmulq_f64(vc0, vr);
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

    double sys_min_num = vaddvq_f64(vsys_min);
    double sys_nco = vaddvq_f64(vsys_nco);
    double sys_ppnr = vaddvq_f64(vsys_ppnr);
    double cnt45 = vaddvq_f64(vcnt45);
    double cnt70 = vaddvq_f64(vcnt70);

    for (; b < n_banks; b++) {
        double a_b = asset[b], l_b = loans[b], r_b = rwa[b], inv_r = 1.0 / r_b;
        double c0 = cet1_0[b], rn = nco_0[b], rp = ppnr_0[b];
        double an = alpha_nco[b], ap = alpha_ppnr[b];
        double cap = c0 * r_b, cmin = c0, cn = 0.0, cpv = 0.0, cpp = 0.0;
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

    *out_sys_cet1_min = sys_min_num / total_rwa;
    *out_sys_cum_nco = sys_nco;
    *out_sys_cum_ppnr = sys_ppnr;
    *out_b45_share = cnt45 / (double)n_banks;
    *out_b70_share = cnt70 / (double)n_banks;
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
    if (ftruncate(out_fd, (off_t)out_size) != 0) {
        close(out_fd);
        return 7;
    }
    uint8_t *out_base = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_base == MAP_FAILED) {
        close(out_fd);
        return 7;
    }

    double *log_out = (double *)(out_base + 64);
    double *cos_out = log_out + n;
    double *sin_out = cos_out + n;

    uint64_t t0 = read_timer_ticks();
    for (uint64_t i = 0; i < n; i++) {
        log_out[i] = log(u_in[i]);
        cos_out[i] = cos(x_in[i]);
        sin_out[i] = sin(x_in[i]);
    }
    uint64_t t1 = read_timer_ticks();

    uint32_t magic = MAGIC_PROBE, ver = VERSION;
    uint64_t ticks = t1 - t0, freq = read_timer_freq();
    memset(out_base, 0, 64);
    memcpy(out_base + 0, &magic, 4);
    memcpy(out_base + 4, &ver, 4);
    memcpy(out_base + 8, &n, 8);
    memcpy(out_base + 16, &ticks, 8);
    memcpy(out_base + 24, &freq, 8);

    munmap(out_base, (size_t)out_size);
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
    if (st_in.st_size < 64) {
        close(in_fd);
        return 4;
    }
    uint64_t in_size = (uint64_t)st_in.st_size;
    const uint8_t *in_base = mmap(NULL, (size_t)in_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (in_base == MAP_FAILED) {
        close(in_fd);
        return 2;
    }

    uint32_t magic = 0, version = 0;
    memcpy(&magic, in_base + 0, 4);
    memcpy(&version, in_base + 4, 4);
    if (version != VERSION) {
        munmap((void *)in_base, (size_t)in_size);
        close(in_fd);
        return 4;
    }
    if (magic == MAGIC_PROBE) {
        int rc = handle_math_probe(in_base, in_size, &st_in, out_path);
        munmap((void *)in_base, (size_t)in_size);
        close(in_fd);
        return rc;
    }
    if (magic != MAGIC_IN || in_size < sizeof(InHeader)) {
        munmap((void *)in_base, (size_t)in_size);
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
        cursor += bank_count[b];
        if (cursor > hdr.n_obs) return 6;
        total_rwa += rwa[b];
    }
    if (cursor != hdr.n_obs) return 6;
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

    uint64_t out_size = 128ull + 320ull + 144ull * hdr.n_banks + 40ull * hdr.n_mc;
    if (ftruncate(out_fd, (off_t)out_size) != 0) {
        close(out_fd);
        return 7;
    }
    uint8_t *out_base = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_base == MAP_FAILED) {
        close(out_fd);
        return 7;
    }

    double *H_time = mmap(
        NULL, (size_t)hdr.n_quarters * P_REG * sizeof(double),
        PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0
    );
    if (H_time == MAP_FAILED) {
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 7;
    }

    double *p = (double *)(out_base + 128);
    double *nco_theta    = p; p += 6;
    double *nco_se_bank  = p; p += 6;
    double *nco_se_dk    = p; p += 6;
    double *ppnr_theta   = p; p += 6;
    double *ppnr_se_bank = p; p += 6;
    double *ppnr_se_dk   = p; p += 6;
    double *base_sys_sum = p; p += 2;
    double *sev_sys_sum  = p; p += 2;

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

    double nco_r2 = 0.0, ppnr_r2 = 0.0;
    if (!estimate_panel_fe_neon(
            hdr.n_banks, hdr.n_obs, hdr.n_quarters, hdr.dk_lag,
            bank_start, bank_count, obs_time_id,
            y_nco, y_nco_lag, x0_unemp, x1_gdp, x2_bbb, x3_slope, x4_hpi,
            H_time, nco_theta, nco_se_bank, nco_se_dk, alpha_nco, &nco_r2)) {
        return 6;
    }
    if (!estimate_panel_fe_neon(
            hdr.n_banks, hdr.n_obs, hdr.n_quarters, hdr.dk_lag,
            bank_start, bank_count, obs_time_id,
            y_ppnr, y_ppnr_lag, x0_unemp, x1_gdp, x2_bbb, x3_slope, x4_hpi,
            H_time, ppnr_theta, ppnr_se_bank, ppnr_se_dk, alpha_ppnr, &ppnr_r2)) {
        return 6;
    }
    uint64_t t_s1 = read_timer_ticks();

    double base_sys_min = 0.0, base_b45 = 0.0, base_b70 = 0.0;
    double sev_sys_min = 0.0, sev_b45 = 0.0, sev_b70 = 0.0;
    run_9q_deterministic_neon(
        hdr.n_banks, base_macro, nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        asset, loans, rwa, cet1_0, nco_0, ppnr_0,
        hdr.tax_rate, hdr.reserve_build_k, hdr.cet1_thresh_min, hdr.cet1_thresh_buf, total_rwa,
        base_cum_nco, base_cum_prov, base_cum_ppnr, base_cet1_end, base_cet1_min, base_scb,
        &base_sys_min, &base_sys_sum[0], &base_sys_sum[1], &base_b45, &base_b70
    );
    run_9q_deterministic_neon(
        hdr.n_banks, sev_macro, nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        asset, loans, rwa, cet1_0, nco_0, ppnr_0,
        hdr.tax_rate, hdr.reserve_build_k, hdr.cet1_thresh_min, hdr.cet1_thresh_buf, total_rwa,
        sev_cum_nco, sev_cum_prov, sev_cum_ppnr, sev_cet1_end, sev_cet1_min, sev_scb,
        &sev_sys_min, &sev_sys_sum[0], &sev_sys_sum[1], &sev_b45, &sev_b70
    );
    uint64_t t_s2 = read_timer_ticks();

    /* Stage 3: NEON-vectorized 2-bank-wide Monte Carlo Macro Stress Fan */
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        mc_b_mean[b] = 0.0;
        mc_b_worst[b] = 1e30;
        mc_b_b45[b] = 0.0;
        mc_b_b70[b] = 0.0;
    }

    uint64_t rng_state = hdr.mc_seed;
    float64x2_t vrho_n = vdupq_n_f64(nco_theta[0]);
    float64x2_t vrho_p = vdupq_n_f64(ppnr_theta[0]);
    float64x2_t vzero = vdupq_n_f64(0.0);
    float64x2_t vone = vdupq_n_f64(1.0);
    float64x2_t vomt = vdupq_n_f64(1.0 - hdr.tax_rate);
    float64x2_t vresk = vdupq_n_f64(hdr.reserve_build_k);
    float64x2_t vtmin = vdupq_n_f64(hdr.cet1_thresh_min);
    float64x2_t vtbuf = vdupq_n_f64(hdr.cet1_thresh_buf);
    double inv_total_rwa = 1.0 / total_rwa;
    double inv_nb = 1.0 / (double)hdr.n_banks;

    for (uint64_t m = 0; m < hdr.n_mc; m++) {
        double eta[N_MACRO] = {0.0, 0.0, 0.0, 0.0, 0.0};
        double m_nco[HORIZON_Q], m_ppnr[HORIZON_Q];

        for (int q = 0; q < HORIZON_Q; q++) {
            double z[6];
            for (int pr = 0; pr < 3; pr++) {
                uint64_t r1 = splitmix64_next(&rng_state);
                uint64_t r2 = splitmix64_next(&rng_state);
                double u1 = u01_from_u64(r1);
                double u2 = u01_from_u64(r2);
                double rad = sqrt(-2.0 * log(u1));
                double ang = TWO_PI * u2;
                z[2 * pr]     = rad * cos(ang);
                z[2 * pr + 1] = rad * sin(ang);
            }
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

        float64x2_t vsys_min = vzero, vsys_nco = vzero, vsys_ppnr = vzero;
        float64x2_t vcnt45 = vzero, vcnt70 = vzero;

        uint64_t b = 0;
        for (; b + 1 < hdr.n_banks; b += 2) {
            float64x2_t va = vld1q_f64(asset + b);
            float64x2_t vl = vld1q_f64(loans + b);
            float64x2_t vr = vld1q_f64(rwa + b);
            float64x2_t vinvr = vdivq_f64(vone, vr);
            float64x2_t vc0 = vld1q_f64(cet1_0 + b);
            float64x2_t vrn = vld1q_f64(nco_0 + b);
            float64x2_t vrp = vld1q_f64(ppnr_0 + b);
            float64x2_t van = vld1q_f64(alpha_nco + b);
            float64x2_t vap = vld1q_f64(alpha_ppnr + b);
            float64x2_t vcap = vmulq_f64(vc0, vr);
            float64x2_t vcmin = vc0;
            float64x2_t vcn = vzero, vcpp = vzero;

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
                vcmin = vminq_f64(vcmin, vmulq_f64(vcap, vinvr));
                vcn = vaddq_f64(vcn, vnco_q);
                vcpp = vaddq_f64(vcpp, vppnr_q);
                vrn = vrn_next;
                vrp = vrp_next;
            }

            vsys_min = vfmaq_f64(vsys_min, vcmin, vr);
            vsys_nco = vaddq_f64(vsys_nco, vcn);
            vsys_ppnr = vaddq_f64(vsys_ppnr, vcpp);
            vst1q_f64(mc_b_mean + b, vaddq_f64(vld1q_f64(mc_b_mean + b), vcmin));
            vst1q_f64(mc_b_worst + b, vminq_f64(vld1q_f64(mc_b_worst + b), vcmin));
            float64x2_t b45 = vbslq_f64(vcltq_f64(vcmin, vtmin), vone, vzero);
            float64x2_t b70 = vbslq_f64(vcltq_f64(vcmin, vtbuf), vone, vzero);
            vcnt45 = vaddq_f64(vcnt45, b45);
            vcnt70 = vaddq_f64(vcnt70, b70);
            vst1q_f64(mc_b_b45 + b, vaddq_f64(vld1q_f64(mc_b_b45 + b), b45));
            vst1q_f64(mc_b_b70 + b, vaddq_f64(vld1q_f64(mc_b_b70 + b), b70));
        }

        double sys_min_num = vaddvq_f64(vsys_min);
        double sys_nco = vaddvq_f64(vsys_nco);
        double sys_ppnr = vaddvq_f64(vsys_ppnr);
        double cnt45 = vaddvq_f64(vcnt45);
        double cnt70 = vaddvq_f64(vcnt70);

        for (; b < hdr.n_banks; b++) {
            double a_b = asset[b], l_b = loans[b], r_b = rwa[b], inv_r = 1.0 / r_b;
            double c0 = cet1_0[b], rn = nco_0[b], rp = ppnr_0[b];
            double an = alpha_nco[b], ap = alpha_ppnr[b];
            double cap = c0 * r_b, cmin = c0, cn = 0.0, cpp = 0.0;
            for (int q = 0; q < HORIZON_Q; q++) {
                double rn_next = an + nco_theta[0] * rn + m_nco[q];
                if (rn_next < 0.0) rn_next = 0.0;
                double rp_next = ap + ppnr_theta[0] * rp + m_ppnr[q];
                double nco_q = rn_next * l_b;
                double d_nco = rn_next - rn;
                if (d_nco < 0.0) d_nco = 0.0;
                double prov_q = nco_q + hdr.reserve_build_k * d_nco * l_b;
                double ppnr_q = rp_next * a_b;
                double pretax = ppnr_q - prov_q;
                double net_inc = (pretax > 0.0) ? ((1.0 - hdr.tax_rate) * pretax) : pretax;
                cap += net_inc;
                double cet1_q = cap * inv_r;
                if (cet1_q < cmin) cmin = cet1_q;
                cn += nco_q;
                cpp += ppnr_q;
                rn = rn_next;
                rp = rp_next;
            }
            sys_min_num += cmin * r_b;
            sys_nco += cn;
            sys_ppnr += cpp;
            mc_b_mean[b] += cmin;
            if (cmin < mc_b_worst[b]) mc_b_worst[b] = cmin;
            if (cmin < hdr.cet1_thresh_min) { cnt45 += 1.0; mc_b_b45[b] += 1.0; }
            if (cmin < hdr.cet1_thresh_buf) { cnt70 += 1.0; mc_b_b70[b] += 1.0; }
        }

        mc_sys_min[m] = sys_min_num * inv_total_rwa;
        mc_sys_nco[m] = sys_nco;
        mc_sys_ppnr[m] = sys_ppnr;
        mc_b45_share[m] = cnt45 * inv_nb;
        mc_b70_share[m] = cnt70 * inv_nb;
    }

    double inv_mc = 1.0 / (double)hdr.n_mc;
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        mc_b_mean[b] *= inv_mc;
        mc_b_b45[b] *= inv_mc;
        mc_b_b70[b] *= inv_mc;
    }

    uint64_t t_end = read_timer_ticks();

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

    munmap(H_time, (size_t)hdr.n_quarters * P_REG * sizeof(double));
    munmap(out_base, (size_t)out_size);
    close(out_fd);
    munmap((void *)in_base, (size_t)in_size);
    close(in_fd);
    return 0;
}
