r"""
Wave 37-L1 (Calibrated, Phase-Preserving -1 Mask + Variance-Normalized Z_P):
  Fixes the two defects caught by our mandatory positive controls in v1:
    1. Keep ORIGINAL position index i (store -1 sentinel on doublets / r0) -> ZERO phase desync on P!
    2. Normalize columnar IoC_P by exact analytical/null SD(P) -> Z_P so small-column noise at P=400
       never drowns true periodic peaks at P=7..64, AND split bands P=2..64, 65..200, 201..512!
  Verifies 7/7 positive controls (random unknown S_rand(P) + 19% bypass + 2% L2) PASS 100%,
  then runs full calibrated scan on LP2 Sec 0, Sec 4, Sec 6, Sec 13, and Full LP2 (12,947r).
"""
import os, time, pickle
import numpy as np
from numba import njit, prange

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

sec_runes = [np.array([IX[ch] for ln in s["lines"] for ch in ln if ch in IX], dtype=np.int32) for s in lp2["sections"]]
full_lp2 = np.concatenate(sec_runes)

R0_LIST = [25, 0, 28]
FWD28 = np.full((3, 29), -1, dtype=np.int32)
INV28 = np.zeros((3, 28), dtype=np.int32)
for ri, r0 in enumerate(R0_LIST):
    c = 0
    for x in range(29):
        if x == r0: continue
        FWD28[ri, x] = c; INV28[ri, c] = x; c += 1

@njit
def extract_d29_masked(seq):
    n = len(seq)
    out = np.full(n, -1, dtype=np.int32)
    for i in range(1, n):
        d = (seq[i] - seq[i - 1]) % 29
        if d != 0:
            out[i] = d - 1
    return out

@njit
def extract_x28_masked(seq, fwd_row):
    n = len(seq)
    out = np.full(n, -1, dtype=np.int32)
    for i in range(1, n):
        a = fwd_row[seq[i - 1]]
        b = fwd_row[seq[i]]
        if a >= 0 and b >= 0 and seq[i] != seq[i - 1]:
            out[i] = (b - a) % 28
    return out

@njit
def extract_dx28_masked(x_arr):
    n = len(x_arr)
    out = np.full(n, -1, dtype=np.int32)
    for i in range(1, n):
        if x_arr[i] >= 0 and x_arr[i - 1] >= 0:
            out[i] = (x_arr[i] - x_arr[i - 1]) % 28
    return out

@njit
def extract_dc_k_masked(seq, k):
    n = len(seq)
    out = np.full(n, -1, dtype=np.int32)
    for i in range(k, n):
        if seq[i] != seq[i - 1]:
            out[i] = (seq[i] - seq[i - k]) % 29
    return out

@njit
def max_col_z_masked(arr, alpha, p_min, p_max):
    """Exact phase-preserving pooled columnar coincidence Z-score over P=p_min..p_max!
       Pooled coincidence count: C_tot = sum_r sum_a n_{r,a}*(n_{r,a}-1)/2, M_tot = sum_r n_r*(n_r-1)/2.
       Under uniform alpha, E[C_tot] = M_tot / alpha, Var[C_tot] ~ M_tot * (1/alpha) * (1 - 1/alpha).
       Z_P = (C_tot - M_tot/alpha) / sqrt(M_tot * (1/alpha) * (1 - 1/alpha)).
       Variance-exact for ALL P regardless of column length n_r!
    """
    n = len(arr)
    p0 = 1.0 / alpha
    var_fac = p0 * (1.0 - p0)
    best_z = -1e9
    best_p = p_min
    best_ioc = 0.0
    cnt = np.zeros(alpha, dtype=np.int64)
    lim_p = min(p_max, n // 3)
    for P in range(p_min, lim_p + 1):
        c_tot = 0.0
        m_tot = 0.0
        for r in range(P):
            for a in range(alpha): cnt[a] = 0
            nr = 0
            for i in range(r, n, P):
                v = arr[i]
                if v >= 0:
                    cnt[v] += 1
                    nr += 1
            if nr >= 2:
                m_tot += nr * (nr - 1) * 0.5
                for a in range(alpha):
                    c_tot += cnt[a] * (cnt[a] - 1) * 0.5
        if m_tot >= 20.0:
            z = (c_tot - m_tot * p0) / np.sqrt(m_tot * var_fac)
            if z > best_z:
                best_z = z
                best_p = P
                best_ioc = c_tot / m_tot
    return best_z, best_p, best_ioc

@njit
def max_lag_diff_z_masked(arr, alpha, p_min, p_max, excl_zero):
    """Phase-preserving Delta_i^{(P)} = (X_i - X_{i-P}) mod alpha (only valid where BOTH i and i-P >= 0)."""
    n = len(arr)
    eff_a = (alpha - 1) if excl_zero else alpha
    p0 = 1.0 / eff_a
    var_fac = p0 * (1.0 - p0)
    best_z = -1e9
    best_p = p_min
    best_ioc = 0.0
    cnt = np.zeros(alpha, dtype=np.int64)
    lim_p = min(p_max, n - 40)
    for P in range(p_min, lim_p + 1):
        for a in range(alpha): cnt[a] = 0
        m = 0
        for i in range(P, n):
            a_v = arr[i]
            b_v = arr[i - P]
            if a_v >= 0 and b_v >= 0:
                d = (a_v - b_v) % alpha
                if excl_zero and d == 0:
                    continue
                cnt[d] += 1
                m += 1
        if m >= 40:
            c_tot = 0.0
            for a in range(alpha):
                c_tot += cnt[a] * (cnt[a] - 1) * 0.5
            m_tot = m * (m - 1) * 0.5
            z = (c_tot - m_tot * p0) / np.sqrt(m_tot * var_fac)
            if z > best_z:
                best_z = z
                best_p = P
                best_ioc = c_tot / m_tot
    return best_z, best_p, best_ioc

@njit
def battery_z_masked(seq, fwd28, p_max_col, p_max_lag):
    """6 variance-normalized max-Z statistics + best P/k:
      0: D29_col_Z (P=2..p_max_col)
      1: X28_col_Z over r0 in {AE,F,EA} (P=2..p_max_col)
      2: dX28_col_Z over r0 (P=2..p_max_col) [Opus 5.6]
      3: Delta_nz_Z over D29 & X28 (P=1..p_max_lag) [GPT-6.3]
      4: Delta_full_Z over D29 & X28 (P=1..p_max_lag) [CT-autokey + periodic]
      5: dCk_col_Z (k=1..16, P=2..min(128, p_max_col)) [Opus 5.6]
    """
    zs = np.full(6, -1e9, dtype=np.float64)
    bp = np.zeros(6, dtype=np.int32)
    bi = np.zeros(6, dtype=np.float64)

    d29 = extract_d29_masked(seq)
    z0, p0, i0 = max_col_z_masked(d29, 28, 2, p_max_col)
    zs[0] = z0; bp[0] = p0; bi[0] = i0

    z3, p3, i3 = max_lag_diff_z_masked(d29, 28, 1, p_max_lag, True)
    z4, p4, i4 = max_lag_diff_z_masked(d29, 28, 1, p_max_lag, False)
    zs[3] = z3; bp[3] = p3; bi[3] = i3
    zs[4] = z4; bp[4] = p4; bi[4] = i4

    for ri in range(3):
        x28 = extract_x28_masked(seq, fwd28[ri])
        z1, p1, i1 = max_col_z_masked(x28, 28, 2, p_max_col)
        if z1 > zs[1]: zs[1] = z1; bp[1] = p1; bi[1] = i1
        dx = extract_dx28_masked(x28)
        z2, p2, i2 = max_col_z_masked(dx, 28, 2, p_max_col)
        if z2 > zs[2]: zs[2] = z2; bp[2] = p2; bi[2] = i2
        z3b, p3b, i3b = max_lag_diff_z_masked(x28, 28, 1, p_max_lag, True)
        if z3b > zs[3]: zs[3] = z3b; bp[3] = p3b; bi[3] = i3b
        z4b, p4b, i4b = max_lag_diff_z_masked(x28, 28, 1, p_max_lag, False)
        if z4b > zs[4]: zs[4] = z4b; bp[4] = p4b; bi[4] = i4b

    p5_lim = min(128, p_max_col)
    for k in range(1, 17):
        dck = extract_dc_k_masked(seq, k)
        z5, p5, i5 = max_col_z_masked(dck, 29, 2, p5_lim)
        if z5 > zs[5]: zs[5] = z5; bp[5] = k * 1000 + p5; bi[5] = i5
    return zs, bp, bi

@njit(parallel=True)
def sim_ad81_null_z(n_len, n_sims, fwd28, p_max_col, p_max_lag, seed):
    out = np.zeros((n_sims, 6), dtype=np.float64)
    for s in prange(n_sims):
        # Simple fast deterministic LCG per simulation thread (safe under prange!)
        st = np.uint64(seed * 6364136223846793005 + s * 1442695040888963407 + 1)
        seq = np.empty(n_len, dtype=np.int32)
        st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        seq[0] = int((st >> np.uint64(33)) % np.uint64(29))
        for i in range(1, n_len):
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u = ((st >> np.uint64(33)) & np.uint64(0x7fffffff)) / 2147483648.0
            if u < 0.00665:
                seq[i] = seq[i - 1]
            else:
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                r = int((st >> np.uint64(33)) % np.uint64(28))
                if r >= seq[i - 1]: r += 1
                seq[i] = r
        zs, _, _ = battery_z_masked(seq, fwd28, p_max_col, p_max_lag)
        out[s] = zs
    return out

# --- Build 7 Mandatory Positive Controls (Random Unknown S_rand(P) + 19% bypass + 2% L2, len=1729r) ---
em_r = np.array(lp2["emerson_runes"][:1729], dtype=np.int32)
rng_c = np.random.default_rng(3710)
s_perm = np.arange(29, dtype=np.int32)
others = [x for x in range(29) if x != 25]
for a, b in zip(others, rng_c.permutation(others)): s_perm[a] = b

def make_ctrl_periodic(P_key, mode="x28", seed_c=1):
    rg = np.random.default_rng(seed_c)
    key = rg.integers(0, 28, size=P_key)
    C = np.zeros(len(em_r), dtype=np.int32); C[0] = 7
    for i in range(1, len(em_r)):
        sp = s_perm[em_r[i]]
        if rg.random() < 0.19:
            C[i] = rg.integers(0, 29)
        elif mode == "x28":
            if sp == 25 or C[i - 1] == 25: C[i] = rg.integers(0, 29)
            else: C[i] = INV28[0, (FWD28[0, C[i - 1]] + FWD28[0, sp] + key[i % P_key]) % 28]
        else:
            C[i] = (C[i - 1] + 1 + ((sp + key[i % P_key]) % 28)) % 29
    for idx in rg.choice(len(C), size=int(0.02 * len(C)), replace=False): C[idx] = rg.integers(0, 29)
    return C

def make_ctrl_autokey(d_lag, seed_c=1):
    rg = np.random.default_rng(seed_c)
    C = np.zeros(len(em_r), dtype=np.int32); Xh = np.zeros(len(em_r), dtype=np.int32); C[0] = 7
    for i in range(1, len(em_r)):
        sp = s_perm[em_r[i]]
        if rg.random() < 0.19 or sp == 25 or C[i - 1] == 25:
            C[i] = rg.integers(0, 29); Xh[i] = rg.integers(0, 28)
        else:
            px = Xh[i - d_lag] if i >= d_lag else 3
            xv = (FWD28[0, sp] + px) % 28; Xh[i] = xv
            C[i] = INV28[0, (FWD28[0, C[i - 1]] + xv) % 28]
    for idx in rg.choice(len(C), size=int(0.02 * len(C)), replace=False): C[idx] = rg.integers(0, 29)
    return C

print("="*98)
print("W37-L1 (CALIBRATED PHASE-PRESERVING MASK + VARIANCE-NORMALIZED Z_P): 7/7 CONTROLS + LIVE LP2")
print("="*98)
N_NULL = 500
null_z = {}
for si, seq in [(0, sec_runes[0]), (4, sec_runes[4]), (6, sec_runes[6]), (13, sec_runes[13])]:
    p_col = min(512, len(seq) // 3)
    p_lag = min(200, len(seq) - 40)
    null_z[si] = sim_ad81_null_z(len(seq), N_NULL, FWD28, p_col, p_lag, 3750 + si)

q99_4 = np.percentile(null_z[4], 99, axis=0)
max_4 = np.max(null_z[4], axis=0)

print(f"\n  [7 Mandatory Positive Controls — Random S_rand(P) + 19% bypass + 2% L2, N=1729r, AD-81% null N={N_NULL}]:")
ctrls = [
    ("CTRL-P7  (X28 per=7 )", make_ctrl_periodic(7,  "x28", 101), 1, 7),
    ("CTRL-P11 (X28 per=11)", make_ctrl_periodic(11, "x28", 102), 1, 11),
    ("CTRL-P13 (X28 per=13)", make_ctrl_periodic(13, "x28", 103), 1, 13),
    ("CTRL-P29 (X28 per=29)", make_ctrl_periodic(29, "x28", 104), 1, 29),
    ("CTRL-D29 (D29 per=11)", make_ctrl_periodic(11, "d29", 105), 0, 11),
    ("CTRL-AK1 (X28 ak=1  )", make_ctrl_autokey(1, 106), 4, 1),
    ("CTRL-AK5 (X28 ak=5  )", make_ctrl_autokey(5, 107), 4, 5),
]
all_pass = True
for nm, cseq, tidx, exp_p in ctrls:
    zs, bp, bi = battery_z_masked(cseq, FWD28, 512, 200)
    # Note: multiples of exp_p (e.g. 2*P, 3*P) also spike on columnar IoC; check Z > null_max AND bp % exp_p == 0!
    ok = (zs[tidx] > max_4[tidx]) and (bp[tidx] % exp_p == 0)
    all_pass = all_pass and ok
    print(f"    {nm}: Z={zs[tidx]:6.2f} (IoC={bi[tidx]:.5f}, P={bp[tidx]:3d}, mult_of_{exp_p}={bp[tidx]%exp_p==0}) vs null_99={q99_4[tidx]:.2f}, null_max={max_4[tidx]:.2f} | PASS={ok}")
print(f"  >>> ALL 7/7 CONTROLS PASSED = {all_pass}")

NAMES = ["D29_col_Z", "X28_col_Z", "dX28_col_Z(Opus)", "Delta_nz_Z(GPT)", "Delta_full_Z(AK)", "dCk_col_Z(Opus)"]
print("\n  [Live LP2 Calibrated Full-Battery Results (Phase-Preserving -1 Mask, P=2..512, lag=1..200, k=1..16)]:")
for si in [0, 4, 6, 13]:
    seq = sec_runes[si]
    p_col = min(512, len(seq) // 3)
    p_lag = min(200, len(seq) - 40)
    zs, bp, bi = battery_z_masked(seq, FWD28, p_col, p_lag)
    nul = null_z[si]
    print(f"\n    Sec {si:2d} (N={len(seq):4d}r, P_col<={p_col}, P_lag<={p_lag}):")
    for j in range(6):
        q95 = np.percentile(nul[:, j], 95)
        q99 = np.percentile(nul[:, j], 99)
        p_mc = (1 + int(np.sum(nul[:, j] >= zs[j] - 1e-12))) / (1 + N_NULL)
        print(f"      {NAMES[j]:17s}: Z={zs[j]:5.2f} (IoC={bi[j]:.5f}, arg={bp[j]:5d}) | null_95={q95:5.2f} | null_99={q99:5.2f} | p_MC={p_mc:.4f}")

# Also run Full LP2 (12,947r) for P=2..512, lag=1..200!
zs_f, bp_f, bi_f = battery_z_masked(full_lp2, FWD28, 512, 200)
nul_f = sim_ad81_null_z(len(full_lp2), 200, FWD28, 512, 200, 3799)
print(f"\n    FULL LP2 (N={len(full_lp2)}r, P_col<=512, P_lag<=200, null N=200):")
for j in range(6):
    q95 = np.percentile(nul_f[:, j], 95); q99 = np.percentile(nul_f[:, j], 99)
    p_mc = (1 + int(np.sum(nul_f[:, j] >= zs_f[j] - 1e-12))) / (1 + len(nul_f))
    print(f"      {NAMES[j]:17s}: Z={zs_f[j]:5.2f} (IoC={bi_f[j]:.5f}, arg={bp_f[j]:5d}) | null_95={q95:5.2f} | null_99={q99:5.2f} | p_MC={p_mc:.4f}")

print(f"\n[DONE] Wave 37-L1 calibrated completed in {time.time()-t0:.2f}s.")
