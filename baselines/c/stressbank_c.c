/*
 * Matched Scalar-C baseline for deluair/stressbank-silicon.
 * Compile: clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror \
 *          baselines/c/stressbank_c.c -lm -o baselines/c/stressbank_c
 *
 * Implements the EXACT same STB1 -> STBO (+ STBM probe) protocol, validation,
 * TOCTOU-free private-copy input read, (st_dev, st_ino) opened-fd aliasing
 * guard BEFORE deferred ftruncate, input & post-compute 0x7FF finiteness guard,
 * deterministic exit codes (0..7), precomputed inv_rwa/cap0 inside timer,
 * scaled Cholesky pivot tolerance, contemporaneous aggregate system CET1 path
 * & trough, panel FE + Bank-Clustered & Driscoll-Kraay SEs, 9-quarter DFAST
 * capital bridge, and SplitMix64 + Box-Muller + Cholesky MC stress fan.
 */

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAGIC_IN    0x31425453u /* "STB1" */
#define MAGIC_OUT   0x4F425453u /* "STBO" */
#define MAGIC_PROBE 0x4D425453u /* "STBM" */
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
#define TRIG_MAX_ABS   524288.0  /* 2^19: < 1e-15 3-part Cody-Waite range */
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
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_timer_freq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ull;
#endif
}

static inline int is_finite_f64_bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFull) != 0x7FFull;
}

static int check_finite_array(const double *arr, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) {
        if (!is_finite_f64_bits(arr[i])) {
            return 0;
        }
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

static inline uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double u01_from_u64(uint64_t z) {
    return ((double)(z >> 11) + 0.5) * 1.1102230246251565404236316680908e-16; /* 2^-53 */
}

/* Cholesky factorization G = L L^T (6x6) with scaled pivot guard + solve + G^-1 */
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
            for (int k = 0; k < j; k++) {
                s -= L[i * P_REG + k] * L[j * P_REG + k];
            }
            if (i == j) {
                double piv_tol = G[i * P_REG + i] * 1e-12;
                if (piv_tol < 1e-30) piv_tol = 1e-30;
                if (!(s > piv_tol)) {
                    return 0; /* Singular / non-PD */
                }
                L[i * P_REG + j] = sqrt(s);
            } else {
                L[i * P_REG + j] = s / L[j * P_REG + j];
            }
        }
    }

    /* Forward solve L w = g */
    double w[P_REG];
    for (int i = 0; i < P_REG; i++) {
        double s = g[i];
        for (int k = 0; k < i; k++) {
            s -= L[i * P_REG + k] * w[k];
        }
        w[i] = s / L[i * P_REG + i];
    }

    /* Backward solve L^T theta = w */
    for (int i = P_REG - 1; i >= 0; i--) {
        double s = w[i];
        for (int k = i + 1; k < P_REG; k++) {
            s -= L[k * P_REG + i] * theta[k];
        }
        theta[i] = s / L[i * P_REG + i];
    }

    /* Compute L^-1 (lower triangular) then G^-1 = (L^-1)^T * L^-1 */
    double Linv[P_REG * P_REG];
    memset(Linv, 0, sizeof(Linv));
    for (int j = 0; j < P_REG; j++) {
        Linv[j * P_REG + j] = 1.0 / L[j * P_REG + j];
        for (int i = j + 1; i < P_REG; i++) {
            double s = 0.0;
            for (int k = j; k < i; k++) {
                s -= L[i * P_REG + k] * Linv[k * P_REG + j];
            }
            Linv[i * P_REG + j] = s / L[i * P_REG + i];
        }
    }

    for (int i = 0; i < P_REG; i++) {
        for (int j = 0; j < P_REG; j++) {
            double s = 0.0;
            int k0 = (i > j) ? i : j;
            for (int k = k0; k < P_REG; k++) {
                s += Linv[k * P_REG + i] * Linv[k * P_REG + j];
            }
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
        for (int j = 0; j < P_REG; j++) {
            double s = 0.0;
            for (int k = 0; k < P_REG; k++) {
                s += G_inv[i * P_REG + k] * M[k * P_REG + j];
            }
            tmp[i * P_REG + j] = s;
        }
    }
    for (int i = 0; i < P_REG; i++) {
        double v = 0.0;
        for (int k = 0; k < P_REG; k++) {
            v += tmp[i * P_REG + k] * G_inv[k * P_REG + i];
        }
        v *= scale;
        se_out[i] = (v > 0.0) ? sqrt(v) : 0.0;
    }
}

static int estimate_panel_fe(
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
    double *H_time, /* scratch: n_quarters * 6 doubles */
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

    /* Pass 1A: Within-bank demeaning & normal equations */
    for (uint64_t b = 0; b < n_banks; b++) {
        uint64_t s = bank_start[b];
        uint64_t c = bank_count[b];
        double inv_c = 1.0 / (double)c;
        double my = 0.0;
        double mz[P_REG] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        for (uint64_t r = s; r < s + c; r++) {
            my += y[r];
            mz[0] += y_lag[r];
            mz[1] += x0[r];
            mz[2] += x1[r];
            mz[3] += x2[r];
            mz[4] += x3[r];
            mz[5] += x4[r];
        }
        my *= inv_c;
        for (int j = 0; j < P_REG; j++) mz[j] *= inv_c;

        for (uint64_t r = s; r < s + c; r++) {
            double yt = y[r] - my;
            double zt[P_REG];
            zt[0] = y_lag[r] - mz[0];
            zt[1] = x0[r] - mz[1];
            zt[2] = x1[r] - mz[2];
            zt[3] = x2[r] - mz[3];
            zt[4] = x3[r] - mz[4];
            zt[5] = x4[r] - mz[5];
            tss += yt * yt;
            for (int i = 0; i < P_REG; i++) {
                double zi = zt[i];
                g[i] += zi * yt;
                for (int j = 0; j < P_REG; j++) {
                    G[i * P_REG + j] += zi * zt[j];
                }
            }
        }
    }

    double G_inv[P_REG * P_REG];
    if (!cholesky_solve_inv6(G, g, theta_out, G_inv)) {
        return 0;
    }

    /* Pass 1B: Fixed effects, residuals, Bank-clustered & Driscoll-Kraay time scores */
    double M_bank[P_REG * P_REG];
    memset(M_bank, 0, sizeof(M_bank));
    memset(H_time, 0, (size_t)n_quarters * P_REG * sizeof(double));
    double rss = 0.0;

    for (uint64_t b = 0; b < n_banks; b++) {
        uint64_t s = bank_start[b];
        uint64_t c = bank_count[b];
        double inv_c = 1.0 / (double)c;
        double my = 0.0;
        double mz[P_REG] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

        for (uint64_t r = s; r < s + c; r++) {
            my += y[r];
            mz[0] += y_lag[r];
            mz[1] += x0[r];
            mz[2] += x1[r];
            mz[3] += x2[r];
            mz[4] += x3[r];
            mz[5] += x4[r];
        }
        my *= inv_c;
        for (int j = 0; j < P_REG; j++) mz[j] *= inv_c;

        double a_b = my;
        for (int j = 0; j < P_REG; j++) a_b -= mz[j] * theta_out[j];
        alpha_out[b] = a_b;

        double sb[P_REG] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (uint64_t r = s; r < s + c; r++) {
            double yt = y[r] - my;
            double zt[P_REG];
            zt[0] = y_lag[r] - mz[0];
            zt[1] = x0[r] - mz[1];
            zt[2] = x1[r] - mz[2];
            zt[3] = x2[r] - mz[3];
            zt[4] = x3[r] - mz[4];
            zt[5] = x4[r] - mz[5];
            double pred = 0.0;
            for (int j = 0; j < P_REG; j++) pred += zt[j] * theta_out[j];
            double e = yt - pred;
            rss += e * e;

            double *ht = H_time + obs_time_id[r] * P_REG;
            for (int j = 0; j < P_REG; j++) {
                double sc = zt[j] * e;
                sb[j] += sc;
                ht[j] += sc;
            }
        }
        for (int i = 0; i < P_REG; i++) {
            for (int j = 0; j < P_REG; j++) {
                M_bank[i * P_REG + j] += sb[i] * sb[j];
            }
        }
    }

    *r2_out = (tss > 0.0) ? (1.0 - rss / tss) : 0.0;

    double dof = (double)(n_obs - n_banks - P_REG);
    double c_bank = ((double)n_banks / (double)(n_banks - 1)) * ((double)(n_obs - 1) / dof);
    sandwich_se6(G_inv, M_bank, c_bank, se_bank_out);

    /* Driscoll-Kraay Lag-L Bartlett kernel meat */
    double M_dk[P_REG * P_REG];
    memset(M_dk, 0, sizeof(M_dk));
    for (uint32_t t = 0; t < n_quarters; t++) {
        const double *ht = H_time + (size_t)t * P_REG;
        for (int i = 0; i < P_REG; i++) {
            for (int j = 0; j < P_REG; j++) {
                M_dk[i * P_REG + j] += ht[i] * ht[j];
            }
        }
    }
    for (uint32_t lag = 1; lag <= dk_lag && lag < n_quarters; lag++) {
        double wt = 1.0 - (double)lag / (double)(dk_lag + 1u);
        for (uint32_t t = lag; t < n_quarters; t++) {
            const double *ht = H_time + (size_t)t * P_REG;
            const double *hl = H_time + (size_t)(t - lag) * P_REG;
            for (int i = 0; i < P_REG; i++) {
                for (int j = 0; j < P_REG; j++) {
                    M_dk[i * P_REG + j] += wt * (ht[i] * hl[j] + hl[i] * ht[j]);
                }
            }
        }
    }
    double c_dk = (double)n_obs / dof;
    sandwich_se6(G_inv, M_dk, c_dk, se_dk_out);
    return 1;
}

static void run_9q_deterministic(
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

    double rho_n = nco_theta[0];
    double rho_p = ppnr_theta[0];
    double one_minus_tax = 1.0 - tax_rate;

    double sys_cap[HORIZON_Q] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double sys_min_num = 0.0;
    double sys_nco = 0.0;
    double sys_ppnr = 0.0;
    uint64_t cnt45 = 0, cnt70 = 0;

    for (uint64_t b = 0; b < n_banks; b++) {
        double a_b = asset[b];
        double l_b = loans[b];
        double r_b = rwa[b];
        double inv_r = inv_rwa[b];
        double c0 = cet1_0[b];
        double rn = nco_0[b];
        double rp = ppnr_0[b];
        double an = alpha_nco[b];
        double ap = alpha_ppnr[b];
        double cap = cap0[b];
        double cmin = c0;
        double cn = 0.0, cpv = 0.0, cpp = 0.0;

        for (int q = 0; q < HORIZON_Q; q++) {
            double rn_next = an + rho_n * rn + m_nco[q];
            if (rn_next < 0.0) rn_next = 0.0;
            double rp_next = ap + rho_p * rp + m_ppnr[q];

            double nco_q = rn_next * l_b;
            double d_nco = rn_next - rn;
            if (d_nco < 0.0) d_nco = 0.0;
            double prov_q = nco_q + reserve_build_k * d_nco * l_b;
            double ppnr_q = rp_next * a_b;

            double pretax = ppnr_q - prov_q;
            double net_inc = (pretax > 0.0) ? (one_minus_tax * pretax) : pretax;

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
        double scb = c0 - cmin;
        if (scb < 0.0) scb = 0.0;

        out_cum_nco[b] = cn;
        out_cum_prov[b] = cpv;
        out_cum_ppnr[b] = cpp;
        out_cet1_end[b] = cend;
        out_cet1_min[b] = cmin;
        out_scb_proxy[b] = scb;

        sys_min_num += cmin * r_b;
        sys_nco += cn;
        sys_ppnr += cpp;
        if (cmin < thresh_min) cnt45++;
        if (cmin < thresh_buf) cnt70++;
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
    *out_b45_share = (double)cnt45 * inv_nb;
    *out_b70_share = (double)cnt70 * inv_nb;
}

static int handle_math_probe(
    const uint8_t *in_base,
    uint64_t in_size,
    const struct stat *st_in,
    const char *out_path
) {
    /* Header: 64B (magic, version, n_points, ...) + u_log[n] + x_trig[n] */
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

    /* TOCTOU-free open without O_TRUNC -> fstat aliasing check BEFORE any truncate */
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

    uint64_t out_size = 64ull + n * 24ull; /* log[n], cos[n], sin[n] */
    uint8_t *out_buf = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        close(out_fd);
        return 7;
    }

    double *log_out = (double *)(out_buf + 64);
    double *cos_out = log_out + n;
    double *sin_out = cos_out + n;

    uint64_t t0 = read_timer_ticks();
    for (uint64_t i = 0; i < n; i++) {
        log_out[i] = log(u_in[i]);
        cos_out[i] = cos(x_in[i]);
        sin_out[i] = sin(x_in[i]);
    }
    uint64_t t1 = read_timer_ticks();

    /* Post-compute 0x7FF finiteness guard BEFORE touching out_fd */
    if (!check_finite_array(log_out, 3 * n)) {
        munmap(out_buf, (size_t)out_size);
        close(out_fd);
        return 5;
    }

    uint32_t magic = MAGIC_PROBE;
    uint32_t ver = VERSION;
    uint64_t ticks = t1 - t0;
    uint64_t freq = read_timer_freq();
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
    if (argc != 3) {
        return 1;
    }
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

    /* Copy entire input into private anonymous memory (true TOCTOU protection) */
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

    /* Validate header integers & overflow-safe expected size */
    if (hdr.n_banks < 2 || hdr.n_banks > MAX_BANKS) return 4;
    if (hdr.n_obs < 2 * hdr.n_banks || hdr.n_obs > MAX_OBS) return 4;
    if (hdr.n_obs <= hdr.n_banks + P_REG) return 4;
    if (hdr.n_quarters < 2 || hdr.n_quarters > MAX_QUARTERS) return 4;
    if (hdr.dk_lag > MAX_DK_LAG) return 4;
    if (hdr.n_mc < 1 || hdr.n_mc > MAX_MC) return 4;
    if (hdr.flags != 0 || hdr.reserved0 != 0) return 4;

    uint64_t expected_in = 128ull + 960ull + hdr.n_banks * 64ull + hdr.n_obs * 80ull;
    if (in_size != expected_in) return 4;

    /* Finiteness check across ALL header + payload doubles (exit 5) */
    if (!is_finite_f64_bits(hdr.tax_rate) ||
        !is_finite_f64_bits(hdr.reserve_build_k) ||
        !is_finite_f64_bits(hdr.cet1_thresh_min) ||
        !is_finite_f64_bits(hdr.cet1_thresh_buf)) {
        return 5;
    }

    const double *macro_block = (const double *)(in_base + 128);
    if (!check_finite_array(macro_block, 120)) return 5;

    const double *base_macro = macro_block;          /* 45 */
    const double *sev_macro  = base_macro + 45;      /* 45 */
    const double *phi_macro  = sev_macro + 45;       /* 5 */
    const double *chol_macro = phi_macro + 5;        /* 25 */

    const uint8_t *bank_ptr = in_base + 128 + 960;
    const double *asset   = (const double *)bank_ptr;
    const double *loans   = asset + hdr.n_banks;
    const double *rwa     = loans + hdr.n_banks;
    const double *cet1_0  = rwa + hdr.n_banks;
    const double *nco_0   = cet1_0 + hdr.n_banks;
    const double *ppnr_0  = nco_0 + hdr.n_banks;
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

    /* Domain checks (exit 6), including uint64 wraparound-free partition check */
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

    /* TOCTOU-free output open WITHOUT O_TRUNC -> fstat(out_fd) BEFORE any truncate */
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

    /* Private anonymous output staging + scratch (out_fd untouched until all checks pass) */
    uint64_t out_size = 128ull + 496ull + 144ull * hdr.n_banks + 40ull * hdr.n_mc;
    uint8_t *out_base = mmap(NULL, (size_t)out_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_base == MAP_FAILED) {
        close(out_fd);
        return 7;
    }

    size_t ht_bytes = (size_t)hdr.n_quarters * P_REG * sizeof(double);
    size_t scratch_bytes = ht_bytes + (size_t)hdr.n_banks * 2u * sizeof(double);
    uint8_t *scratch = mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) {
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 7;
    }
    double *H_time  = (double *)scratch;
    double *inv_rwa = (double *)(scratch + ht_bytes);
    double *cap0    = inv_rwa + hdr.n_banks;

    /* Map output arrays (128B header + 496B fixed summary + 18*nb + 5*nmc) */
    double *p = (double *)(out_base + 128);
    double *nco_theta    = p; p += 6;
    double *nco_se_bank  = p; p += 6;
    double *nco_se_dk    = p; p += 6;
    double *ppnr_theta   = p; p += 6;
    double *ppnr_se_bank = p; p += 6;
    double *ppnr_se_dk   = p; p += 6;
    double *base_sys_sum = p; p += 4; /* cum_nco, cum_ppnr, wavg_bank_min, sys_end */
    double *sev_sys_sum  = p; p += 4; /* cum_nco, cum_ppnr, wavg_bank_min, sys_end */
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

    /* === STAGE 1: Panel FE Satellite Regressions === */
    double nco_r2 = 0.0, ppnr_r2 = 0.0;
    if (!estimate_panel_fe(
            hdr.n_banks, hdr.n_obs, hdr.n_quarters, hdr.dk_lag,
            bank_start, bank_count, obs_time_id,
            y_nco, y_nco_lag, x0_unemp, x1_gdp, x2_bbb, x3_slope, x4_hpi,
            H_time, nco_theta, nco_se_bank, nco_se_dk, alpha_nco, &nco_r2)) {
        munmap(scratch, scratch_bytes);
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 6;
    }
    if (!estimate_panel_fe(
            hdr.n_banks, hdr.n_obs, hdr.n_quarters, hdr.dk_lag,
            bank_start, bank_count, obs_time_id,
            y_ppnr, y_ppnr_lag, x0_unemp, x1_gdp, x2_bbb, x3_slope, x4_hpi,
            H_time, ppnr_theta, ppnr_se_bank, ppnr_se_dk, alpha_ppnr, &ppnr_r2)) {
        munmap(scratch, scratch_bytes);
        munmap(out_base, (size_t)out_size);
        close(out_fd);
        return 6;
    }
    uint64_t t_s1 = read_timer_ticks();

    /* === STAGE 2: Official DFAST 2026 Baseline & Severely Adverse === */
    double base_sys_min = 0.0, base_b45 = 0.0, base_b70 = 0.0;
    double sev_sys_min = 0.0, sev_b45 = 0.0, sev_b70 = 0.0;
    run_9q_deterministic(
        hdr.n_banks, base_macro, nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        asset, loans, rwa, inv_rwa, cap0, cet1_0, nco_0, ppnr_0,
        hdr.tax_rate, hdr.reserve_build_k, hdr.cet1_thresh_min, hdr.cet1_thresh_buf,
        inv_total_rwa, inv_nb,
        base_cum_nco, base_cum_prov, base_cum_ppnr, base_cet1_end, base_cet1_min, base_scb,
        &base_sys_min, &base_sys_sum[0], &base_sys_sum[1], &base_sys_sum[2], &base_sys_sum[3],
        base_sys_path, &base_b45, &base_b70
    );
    run_9q_deterministic(
        hdr.n_banks, sev_macro, nco_theta, ppnr_theta, alpha_nco, alpha_ppnr,
        asset, loans, rwa, inv_rwa, cap0, cet1_0, nco_0, ppnr_0,
        hdr.tax_rate, hdr.reserve_build_k, hdr.cet1_thresh_min, hdr.cet1_thresh_buf,
        inv_total_rwa, inv_nb,
        sev_cum_nco, sev_cum_prov, sev_cum_ppnr, sev_cet1_end, sev_cet1_min, sev_scb,
        &sev_sys_min, &sev_sys_sum[0], &sev_sys_sum[1], &sev_sys_sum[2], &sev_sys_sum[3],
        sev_sys_path, &sev_b45, &sev_b70
    );
    uint64_t t_s2 = read_timer_ticks();

    /* === STAGE 3: Monte Carlo Macro Stress Fan === */
    for (uint64_t b = 0; b < hdr.n_banks; b++) {
        mc_b_mean[b] = 0.0;
        mc_b_worst[b] = 1e30;
        mc_b_b45[b] = 0.0;
        mc_b_b70[b] = 0.0;
    }

    uint64_t rng_state = hdr.mc_seed;
    double rho_n = nco_theta[0];
    double rho_p = ppnr_theta[0];
    double one_minus_tax = 1.0 - hdr.tax_rate;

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
                for (int j = 0; j <= k; j++) {
                    shock += chol_macro[k * N_MACRO + j] * z[j];
                }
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
        double sys_nco = 0.0;
        double sys_ppnr = 0.0;
        double cnt45 = 0.0, cnt70 = 0.0;

        for (uint64_t b = 0; b < hdr.n_banks; b++) {
            double a_b = asset[b];
            double l_b = loans[b];
            double inv_r = inv_rwa[b];
            double c0 = cet1_0[b];
            double rn = nco_0[b];
            double rp = ppnr_0[b];
            double an = alpha_nco[b];
            double ap = alpha_ppnr[b];
            double cap = cap0[b];
            double cmin = c0;
            double cn = 0.0, cpp = 0.0;

            for (int q = 0; q < HORIZON_Q; q++) {
                double rn_next = an + rho_n * rn + m_nco[q];
                if (rn_next < 0.0) rn_next = 0.0;
                double rp_next = ap + rho_p * rp + m_ppnr[q];

                double nco_q = rn_next * l_b;
                double d_nco = rn_next - rn;
                if (d_nco < 0.0) d_nco = 0.0;
                double prov_q = nco_q + hdr.reserve_build_k * d_nco * l_b;
                double ppnr_q = rp_next * a_b;

                double pretax = ppnr_q - prov_q;
                double net_inc = (pretax > 0.0) ? (one_minus_tax * pretax) : pretax;

                cap += net_inc;
                sys_cap[q] += cap;
                double cet1_q = cap * inv_r;
                if (cet1_q < cmin) cmin = cet1_q;

                cn += nco_q;
                cpp += ppnr_q;
                rn = rn_next;
                rp = rp_next;
            }

            sys_nco += cn;
            sys_ppnr += cpp;
            mc_b_mean[b] += cmin;
            if (cmin < mc_b_worst[b]) mc_b_worst[b] = cmin;
            if (cmin < hdr.cet1_thresh_min) {
                cnt45 += 1.0;
                mc_b_b45[b] += 1.0;
            }
            if (cmin < hdr.cet1_thresh_buf) {
                cnt70 += 1.0;
                mc_b_b70[b] += 1.0;
            }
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
        mc_b_mean[b] *= inv_mc;
        mc_b_b45[b] *= inv_mc;
        mc_b_b70[b] *= inv_mc;
    }

    uint64_t t_end = read_timer_ticks();

    /* Post-compute 0x7FF NaN/Inf guard across EVERY output scalar & array BEFORE writing */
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
