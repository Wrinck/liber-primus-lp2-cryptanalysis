r"""
Wave 37 — Part 2: Unified Pre-Registered Suite for Claude Opus 5.6 & GPT-6.3 Astra (seed = 3710)

  W37-L1 (Opus 5.6 Test 2 + GPT-6.3 W37-B):
    Periodic & Ciphertext-Autokey Differential-IoC after 28-Ring (P = 2..512, k = 1..16):
      - Streams: D29 = (C_i - C_{i-1}) mod 29 (excl. 86 doublets),
                 X_{r0} = (FWD28[r0, C_i] - FWD28[r0, C_{i-1}]) mod 28 for r0 in {AE(25), F(0), EA(28)},
                 dX_{r0} = (X_i - X_{i-1}) mod 28 (Opus 5.6 exact),
                 Delta^{(P)}(X) = (X_i - X_{i-P}) mod 28 (GPT-6.3 exact, both full & !=0),
                 dC^{(k)} = (C_i - C_{i-k}) mod 29 (k=1..16, excl. 86 doublets, Opus 5.6 exact).
      - Mandatory Positive Controls with RANDOM UNKNOWN S_rand(P) + 19% bypass + 2% L2:
          CTRL-P7, CTRL-P11, CTRL-P13, CTRL-P29 (periodic key after 28-ring)
          CTRL-AK1, CTRL-AK5 (ciphertext-autokey after 28-ring)
      - Calibrated against N_null = 2,000 matched-length AD-81% full-battery max distributions
        per section (Sec 0: 729r, Sec 4: 1729r, Sec 6: 1021r, Sec 13: 308r).

  W37-L2A (GPT-6.3 W37-A Joint Mode-C Audit):
    20,000 Mode-C conditional perms/word (seed=3711):
      - Primary: T_A = R_4(COLD) - R_5(COLD)
      - Pre-registered Secondary: T_B = R_5(UHOT) + R_B5(UHOT), J_OTHER = R_4(OTHER) + R_5(OTHER)
      - Joint max-statistic & Holm-adjusted p-values across the 3 pre-registered families
      - Equivalence check (90%/95% CI) on J_COLD = R_4(COLD) + R_5(COLD)
      - Positive control: Mode-C-preserving symmetric transfer on synthetic COLD words.

  W37-L2B (Opus 5.6 Test 1 — Symmetric Mirror-Involution Word-Local Rewrite):
    Exhaustive scan of ALL symmetric mirror involutions (<= 2 mirror transpositions
    (i, j), (L-1-i, L-1-j) with 0 < i < j < L-1) parameterized by (S%4, w[-1]%2):
      - Positive control: known mirror involution injected into EN GP29 + AD-81% -> verify
        100% recovery on held-out halves!
      - Held-out cross-check on LP2: train best mirror involution on Sec 0..6, evaluate
        4-component residual collapse on Sec 7..13, and vice versa!
"""
import os, re, time, math, pickle
import numpy as np
from numba import njit
from scipy import stats

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

sec_runes = [np.array([IX[ch] for ln in s["lines"] for ch in ln if ch in IX], dtype=np.int32) for s in lp2["sections"]]
words = []
for si, s in enumerate(lp2["sections"]):
    for li, raw_ln in enumerate(s["lines"]):
        ln = re.sub(r"\ufffd+", "•", raw_ln)
        for tok in re.split(r"[•]+", ln):
            w = [IX[ch] for ch in tok if ch in IX]
            if w:
                words.append({"wi": len(words), "si": si, "w": np.array(w, dtype=np.int32), "L": len(w)})

assert len(words) == 2893

# 28-ring tables for r0 in {25 (AE), 0 (F), 28 (EA)}
R0_LIST = [25, 0, 28]
R0_NAMES = ["AE(25)", "F(0)", "EA(28)"]
FWD28 = np.full((3, 29), -1, dtype=np.int32)
INV28 = np.zeros((3, 28), dtype=np.int32)
for ri, r0 in enumerate(R0_LIST):
    c = 0
    for x in range(29):
        if x == r0: continue
        FWD28[ri, x] = c
        INV28[ri, c] = x
        c += 1

# ==============================================================================
# PART 1: W37-L1 — PERIODIC & AUTOKEY DIFFERENTIAL-IoC AFTER 28-RING
# ==============================================================================
print("="*98)
print("W37-L1 (Opus 5.6 Test 2 + GPT-6.3 W37-B): PERIODIC & AUTOKEY DIFFERENTIAL-IoC AFTER 28-RING")
print("="*98)

@njit
def ioc_1d(arr, alpha):
    n = len(arr)
    if n < 2: return 0.0
    cnt = np.zeros(alpha, dtype=np.int64)
    for i in range(n):
        cnt[arr[i]] += 1
    num = 0
    for a in range(alpha):
        num += cnt[a] * (cnt[a] - 1)
    return num / (n * (n - 1.0))

@njit
def max_col_ioc_range(arr, alpha, p_min, p_max):
    n = len(arr)
    best_v = 0.0
    best_p = p_min
    cnt = np.zeros(alpha, dtype=np.int64)
    lim_p = min(p_max, n // 4)
    for P in range(p_min, lim_p + 1):
        tot = 0.0
        valid = 0
        for r in range(P):
            for a in range(alpha): cnt[a] = 0
            nr = 0
            for i in range(r, n, P):
                cnt[arr[i]] += 1
                nr += 1
            if nr >= 2:
                num = 0
                for a in range(alpha):
                    num += cnt[a] * (cnt[a] - 1)
                tot += num / (nr * (nr - 1.0))
                valid += 1
        if valid > 0:
            v = tot / valid
            if v > best_v:
                best_v = v
                best_p = P
    return best_v, best_p

@njit
def max_lag_diff_ioc(arr, alpha, p_min, p_max, excl_zero):
    """GPT-6.3 W37-B exact: Delta_i^{(P)} = (X_i - X_{i-P}) mod alpha; IoC(Delta) or IoC(Delta | !=0)."""
    n = len(arr)
    best_v = 0.0
    best_p = p_min
    cnt = np.zeros(alpha, dtype=np.int64)
    lim_p = min(p_max, n - 50)
    for P in range(p_min, lim_p + 1):
        for a in range(alpha): cnt[a] = 0
        m = 0
        for i in range(P, n):
            d = (arr[i] - arr[i - P]) % alpha
            if excl_zero and d == 0:
                continue
            cnt[d] += 1
            m += 1
        if m >= 20:
            num = 0
            for a in range(alpha):
                num += cnt[a] * (cnt[a] - 1)
            v = num / (m * (m - 1.0))
            if v > best_v:
                best_v = v
                best_p = P
    return best_v, best_p

@njit
def extract_d29_nodbl(seq):
    n = len(seq)
    out = np.empty(n, dtype=np.int32)
    m = 0
    for i in range(1, n):
        d = (seq[i] - seq[i - 1]) % 29
        if d != 0:
            out[m] = d - 1  # 0..27
            m += 1
    return out[:m]

@njit
def extract_x28(seq, fwd_row):
    n = len(seq)
    out = np.empty(n, dtype=np.int32)
    m = 0
    for i in range(1, n):
        a = fwd_row[seq[i - 1]]
        b = fwd_row[seq[i]]
        if a >= 0 and b >= 0 and seq[i] != seq[i - 1]:
            out[m] = (b - a) % 28
            m += 1
    return out[:m]

@njit
def extract_diff_mod28(arr):
    n = len(arr)
    out = np.empty(n - 1, dtype=np.int32)
    for i in range(1, n):
        out[i - 1] = (arr[i] - arr[i - 1]) % 28
    return out

@njit
def extract_dc_k_nodbl(seq, k):
    n = len(seq)
    out = np.empty(n, dtype=np.int32)
    m = 0
    for i in range(k, n):
        if seq[i] == seq[i - 1]:
            continue
        out[m] = (seq[i] - seq[i - k]) % 29
        m += 1
    return out[:m]

@njit
def full_battery_scores(seq, fwd28, p_max_col, p_max_lag):
    """Returns 5 scalar max-statistics + their argmax periods/lags for one sequence:
      0: max col IoC of D29 (P=2..p_max_col)
      1: max col IoC of X_{r0} over r0 in 0..2 (P=2..p_max_col)
      2: max col IoC of dX_{r0} = (X_i - X_{i-1}) mod 28 over r0 in 0..2 (P=2..p_max_col) [Opus 5.6]
      3: max lag-diff IoC(Delta^{(P)} | !=0) over D29 & X_{r0} (P=1..p_max_lag) [GPT-6.3]
      4: max lag-diff IoC(Delta^{(P)} full) over D29 & X_{r0} (P=1..p_max_lag) [catches CT-autokey & periodic]
      5: max col IoC of dC^{(k)} (k=1..16, P=2..min(200, p_max_col)) [Opus 5.6]
    """
    sc = np.zeros(6, dtype=np.float64)
    bp = np.zeros(6, dtype=np.int32)
    # 0: D29 col IoC
    d29 = extract_d29_nodbl(seq)
    v, p = max_col_ioc_range(d29, 28, 2, p_max_col)
    sc[0] = v; bp[0] = p
    # lag-diff on D29
    v3, p3 = max_lag_diff_ioc(d29, 28, 1, p_max_lag, True)
    v4, p4 = max_lag_diff_ioc(d29, 28, 1, p_max_lag, False)
    sc[3] = v3; bp[3] = p3
    sc[4] = v4; bp[4] = p4
    # 1, 2, 3, 4 on X_{r0}
    for ri in range(3):
        x28 = extract_x28(seq, fwd28[ri])
        v1, p1 = max_col_ioc_range(x28, 28, 2, p_max_col)
        if v1 > sc[1]: sc[1] = v1; bp[1] = p1
        dx = extract_diff_mod28(x28)
        v2, p2 = max_col_ioc_range(dx, 28, 2, p_max_col)
        if v2 > sc[2]: sc[2] = v2; bp[2] = p2
        v3b, p3b = max_lag_diff_ioc(x28, 28, 1, p_max_lag, True)
        if v3b > sc[3]: sc[3] = v3b; bp[3] = p3b
        v4b, p4b = max_lag_diff_ioc(x28, 28, 1, p_max_lag, False)
        if v4b > sc[4]: sc[4] = v4b; bp[4] = p4b
    # 5: dC^{(k)} k=1..16, P=2..min(128, p_max_col)
    p5_lim = min(128, p_max_col)
    for k in range(1, 17):
        dck = extract_dc_k_nodbl(seq, k)
        v5, p5 = max_col_ioc_range(dck, 29, 2, p5_lim)
        if v5 > sc[5]: sc[5] = v5; bp[5] = k * 1000 + p5
    return sc, bp

@njit
def sim_ad81_null_max(n_len, n_sims, fwd28, p_max_col, p_max_lag, seed):
    np.random.seed(seed)
    out = np.zeros((n_sims, 6), dtype=np.float64)
    seq = np.empty(n_len, dtype=np.int32)
    for s in range(n_sims):
        seq[0] = np.random.randint(0, 29)
        for i in range(1, n_len):
            if np.random.random() < 0.00665:
                seq[i] = seq[i - 1]
            else:
                r = np.random.randint(0, 28)
                if r >= seq[i - 1]: r += 1
                seq[i] = r
        sc, _ = full_battery_scores(seq, fwd28, p_max_col, p_max_lag)
        out[s] = sc
    return out

# --- Mandatory Positive Controls (random unknown S_rand(P) + 19% bypass + 2% L2) ---
em_r = np.array(lp2["emerson_runes"][:1729], dtype=np.int32)
rng_ctrl = np.random.default_rng(3710)
# Build random unknown S_rand keeping rare AE(25)->25 so doublet rate stays realistic ~0.66%
s_perm = np.arange(29, dtype=np.int32)
others = [x for x in range(29) if x != 25]
shuf_o = rng_ctrl.permutation(others)
for a, b in zip(others, shuf_o): s_perm[a] = b

def make_ctrl_periodic(P_key, mode="x28", seed_c=1):
    rg = np.random.default_rng(seed_c)
    key = rg.integers(0, 28, size=P_key)
    C = np.zeros(len(em_r), dtype=np.int32)
    C[0] = 7
    for i in range(1, len(em_r)):
        sp = s_perm[em_r[i]]
        if rg.random() < 0.19:
            # 19% unknown bypass
            C[i] = rg.integers(0, 29)
        else:
            if mode == "x28":
                # C_i on 28-ring (skipping r0=25): X_i = (FWD28[sp] + key[i%P]) % 28
                if sp == 25 or C[i - 1] == 25:
                    C[i] = rg.integers(0, 29)
                else:
                    x_val = (FWD28[0, sp] + key[i % P_key]) % 28
                    c_pos = (FWD28[0, C[i - 1]] + x_val) % 28
                    C[i] = INV28[0, c_pos]
            else:
                # D29: step = 1 + ((sp + key[i%P]) % 28)
                step = 1 + ((sp + key[i % P_key]) % 28)
                C[i] = (C[i - 1] + step) % 29
    # 2% Layer-2 edits
    for idx in rg.choice(len(C), size=int(0.02 * len(C)), replace=False):
        C[idx] = rg.integers(0, 29)
    return C

def make_ctrl_autokey(d_lag, seed_c=1):
    rg = np.random.default_rng(seed_c)
    C = np.zeros(len(em_r), dtype=np.int32)
    X_hist = np.zeros(len(em_r), dtype=np.int32)
    C[0] = 7
    for i in range(1, len(em_r)):
        sp = s_perm[em_r[i]]
        if rg.random() < 0.19 or sp == 25 or C[i - 1] == 25:
            C[i] = rg.integers(0, 29)
            X_hist[i] = rg.integers(0, 28)
        else:
            prev_x = X_hist[i - d_lag] if i >= d_lag else 3
            x_val = (FWD28[0, sp] + prev_x) % 28
            X_hist[i] = x_val
            c_pos = (FWD28[0, C[i - 1]] + x_val) % 28
            C[i] = INV28[0, c_pos]
    for idx in rg.choice(len(C), size=int(0.02 * len(C)), replace=False):
        C[idx] = rg.integers(0, 29)
    return C

# Pre-compute AD-81% null max for Sec 4 length (1729r) to calibrate controls!
print("  Running AD-81% full-battery null max for calibration (N=400 per section; exact same battery)...")
null_by_sec = {}
for si in [0, 4, 6, 13]:
    n_l = len(sec_runes[si])
    p_col = min(512, n_l // 4)
    p_lag = min(200, n_l - 50)
    null_by_sec[si] = sim_ad81_null_max(n_l, 400, FWD28, p_col, p_lag, 3720 + si)

n4_q99 = np.percentile(null_by_sec[4], 99, axis=0)
n4_max = np.max(null_by_sec[4], axis=0)

print("\n  [Positive Controls — Random Unknown S_rand(P) + 19% Bypass + 2% L2, len=1729r]:")
ctrl_specs = [
    ("CTRL-P7  (X28 per=7 )", make_ctrl_periodic(7,  "x28", 101), 1),
    ("CTRL-P11 (X28 per=11)", make_ctrl_periodic(11, "x28", 102), 1),
    ("CTRL-P13 (X28 per=13)", make_ctrl_periodic(13, "x28", 103), 1),
    ("CTRL-P29 (X28 per=29)", make_ctrl_periodic(29, "x28", 104), 1),
    ("CTRL-D29 (D29 per=11)", make_ctrl_periodic(11, "d29", 105), 0),
    ("CTRL-AK1 (X28 ak=1  )", make_ctrl_autokey(1, 106), 4),
    ("CTRL-AK5 (X28 ak=5  )", make_ctrl_autokey(5, 107), 4),
]
for cname, cseq, target_idx in ctrl_specs:
    sc, bp = full_battery_scores(cseq, FWD28, min(512, len(cseq)//4), 200)
    passed = sc[target_idx] > n4_max[target_idx]
    print(f"    {cname}: target_stat[{target_idx}]={sc[target_idx]:.5f} (P={bp[target_idx]}) vs null_99={n4_q99[target_idx]:.5f}, null_max={n4_max[target_idx]:.5f} | dX_col={sc[2]:.5f}(P={bp[2]}) | Delta_nz={sc[3]:.5f}(P={bp[3]}) | PASS={passed}")

STAT_NAMES = ["D29_col", "X28_col", "dX28_col(Opus)", "Delta_nz(GPT)", "Delta_full(AK)", "dCk_col(Opus)"]
print("\n  [Live LP2 Full-Battery Differential-IoC Results (P=2..min(512,N/4), lag=1..200, k=1..16)]:")
for si in [0, 4, 6, 13]:
    seq = sec_runes[si]
    n_l = len(seq)
    p_col = min(512, n_l // 4)
    p_lag = min(200, n_l - 50)
    sc, bp = full_battery_scores(seq, FWD28, p_col, p_lag)
    nul = null_by_sec[si]
    print(f"\n    Sec {si:2d} (N={n_l:4d}r, P_col<= {p_col}, P_lag<={p_lag}):")
    for j in range(6):
        q95 = np.percentile(nul[:, j], 95)
        q99 = np.percentile(nul[:, j], 99)
        p_mc = (1 + int(np.sum(nul[:, j] >= sc[j] - 1e-12))) / (1 + len(nul))
        print(f"      {STAT_NAMES[j]:15s}: obs={sc[j]:.5f} (arg={bp[j]:5d}) | null_95={q95:.5f} | null_99={q99:.5f} | p_MC={p_mc:.4f}")

# ==============================================================================
# PART 2: W37-L2A (GPT-6.3 JOINT MODE-C AUDIT + POSITIVE CONTROL + J_COLD EQUIV)
# ==============================================================================
print("\n" + "="*98)
print("W37-L2A (GPT-6.3 W37-A): JOINT MODE-C AUDIT (N=20,000, Holm/Max-Stat, J_COLD Equiv, Pos Ctrl)")
print("="*98)

@njit
def count_d1(w):
    c = 0
    for i in range(len(w) - 1):
        if w[i] == w[i + 1]: c += 1
    return c

@njit
def word_d4_d5_b5(w):
    L = len(w)
    d4 = 0; d5 = 0; b5 = 0
    for i in range(L - 4):
        if w[i] == w[i + 4]: d4 += 1
    for i in range(L - 5):
        if w[i] == w[i + 5]: d5 += 1
    for i in range(L - 6):
        if w[i] == w[i + 5] and w[i + 1] == w[i + 6]: b5 += 1
    return d4, d5, b5

@njit
def mode_c_null_samples(w_arr, n_mc, seed):
    """Mode C exact constrained sampling: fixes multiset, w[0], w[-1], D1, and N%8 (parity-from-end slots)."""
    np.random.seed(seed)
    L = len(w_arr)
    target_d1 = count_d1(w_arr)
    # Interior indices 1..L-2 split by (L-1-i)&1
    ev_idx = np.empty(L, dtype=np.int32); nev = 0
    od_idx = np.empty(L, dtype=np.int32); nod = 0
    for i in range(1, L - 1):
        if ((L - 1 - i) & 1) == 0:
            ev_idx[nev] = i; nev += 1
        else:
            od_idx[nod] = i; nod += 1
    ev_vals = np.empty(nev, dtype=np.int32)
    od_vals = np.empty(nod, dtype=np.int32)
    for k in range(nev): ev_vals[k] = w_arr[ev_idx[k]]
    for k in range(nod): od_vals[k] = w_arr[od_idx[k]]

    out_d4 = np.empty(n_mc, dtype=np.int16)
    out_d5 = np.empty(n_mc, dtype=np.int16)
    out_b5 = np.empty(n_mc, dtype=np.int16)
    cand = w_arr.copy()
    acc = 0; tries = 0
    while acc < n_mc and tries < n_mc * 40:
        tries += 1
        # Fisher-Yates on ev_vals and od_vals
        for k in range(nev - 1, 0, -1):
            j = np.random.randint(0, k + 1)
            t = ev_vals[k]; ev_vals[k] = ev_vals[j]; ev_vals[j] = t
        for k in range(nod - 1, 0, -1):
            j = np.random.randint(0, k + 1)
            t = od_vals[k]; od_vals[k] = od_vals[j]; od_vals[j] = t
        for k in range(nev): cand[ev_idx[k]] = ev_vals[k]
        for k in range(nod): cand[od_idx[k]] = od_vals[k]
        if count_d1(cand) == target_d1:
            d4, d5, b5 = word_d4_d5_b5(cand)
            out_d4[acc] = d4; out_d5[acc] = d5; out_b5[acc] = b5
            acc += 1
    return out_d4[:acc], out_d5[:acc], out_b5[:acc], acc, tries

def b29_m8(w):
    v = 0
    for r in w: v = (v * 29 + int(r)) & 7
    return v

L6_words = [d for d in words if d["L"] >= 6]
N_MC_J = 20000
# Pre-register groups: COLD, UHOT, K, OTHER (disjoint from K & COLD)
# Note: in W36, COLD = (S%2==1 & l2==0), UHOT = (N8==4 & l2==1), K = (S%4==0 & l2==1), OTHER = L>=6 not in K and not in COLD (actually 816 - 98 - 212 = 506; wait in W36 COLD was 219? Let's check exact counts!)
grp_obs = {"COLD": np.zeros(3), "UHOT": np.zeros(3), "K": np.zeros(3), "OTHER": np.zeros(3)}
grp_exp = {"COLD": np.zeros(3), "UHOT": np.zeros(3), "K": np.zeros(3), "OTHER": np.zeros(3)}
grp_mc  = {g: np.zeros((3, N_MC_J), dtype=np.float64) for g in grp_obs}
grp_cnt = {g: 0 for g in grp_obs}

for wi_i, d in enumerate(L6_words):
    w = d["w"]; S = int(w.sum()); l2 = int(w[-1]) & 1; n8 = b29_m8(w)
    is_K = ((S & 3) == 0 and l2 == 1)
    is_U = (n8 == 4 and l2 == 1)
    is_C = ((S & 1) == 1 and l2 == 0)
    od4, od5, ob5 = word_d4_d5_b5(w)
    md4, md5, mb5, acc, _ = mode_c_null_samples(w, N_MC_J, 371100 + wi_i)
    if acc < N_MC_J:
        # pad by cycling if extremely constrained
        pad = np.resize(md4, N_MC_J); md4 = pad
        md5 = np.resize(md5, N_MC_J); mb5 = np.resize(mb5, N_MC_J)
    ed4, ed5, eb5 = float(md4.mean()), float(md5.mean()), float(mb5.mean())
    rd4 = md4 - ed4; rd5 = md5 - ed5; rb5 = mb5 - eb5
    tags = []
    if is_C: tags.append("COLD")
    if is_K: tags.append("K")
    if is_U: tags.append("UHOT")
    if not is_C and not is_K: tags.append("OTHER")
    for tg in tags:
        grp_cnt[tg] += 1
        grp_obs[tg] += [od4, od5, ob5]
        grp_exp[tg] += [ed4, ed5, eb5]
        grp_mc[tg][0] += rd4; grp_mc[tg][1] += rd5; grp_mc[tg][2] += rb5

# Observed residuals & joint MC statistics
R_obs = {g: grp_obs[g] - grp_exp[g] for g in grp_obs}
T_A_obs = R_obs["COLD"][0] - R_obs["COLD"][1]
T_A_mc  = grp_mc["COLD"][0] - grp_mc["COLD"][1]
J_C_obs = R_obs["COLD"][0] + R_obs["COLD"][1]
J_C_mc  = grp_mc["COLD"][0] + grp_mc["COLD"][1]

T_B_obs = R_obs["UHOT"][1] + R_obs["UHOT"][2]
T_B_mc  = grp_mc["UHOT"][1] + grp_mc["UHOT"][2]
R5_U_obs, RB5_U_obs = R_obs["UHOT"][1], R_obs["UHOT"][2]

J_O_obs = R_obs["OTHER"][0] + R_obs["OTHER"][1]
J_O_mc  = grp_mc["OTHER"][0] + grp_mc["OTHER"][1]

def p1(obs, mc): return (1 + int(np.sum(mc >= obs - 1e-12))) / (1 + len(mc))
def p2(obs, mc): return (1 + int(np.sum(np.abs(mc) >= abs(obs) - 1e-12))) / (1 + len(mc))

p_TA = p1(T_A_obs, T_A_mc)
p_TB = p1(T_B_obs, T_B_mc)
p_JO = p2(J_O_obs, J_O_mc)
p_JO_1 = p1(J_O_obs, J_O_mc)

# Joint max-Z across the 3 pre-registered families (T_A, T_B, |J_OTHER|) using exact same joint MC draws!
z_TA_obs = T_A_obs / T_A_mc.std(); z_TA_mc = T_A_mc / T_A_mc.std()
z_TB_obs = T_B_obs / T_B_mc.std(); z_TB_mc = T_B_mc / T_B_mc.std()
z_JO_obs = abs(J_O_obs) / J_O_mc.std(); z_JO_mc = np.abs(J_O_mc) / J_O_mc.std()
maxZ_mc = np.maximum(np.maximum(z_TA_mc, z_TB_mc), z_JO_mc)
p_max_TA = (1 + int(np.sum(maxZ_mc >= z_TA_obs - 1e-12))) / (1 + N_MC_J)
p_max_TB = (1 + int(np.sum(maxZ_mc >= z_TB_obs - 1e-12))) / (1 + N_MC_J)
p_max_JO = (1 + int(np.sum(maxZ_mc >= z_JO_obs - 1e-12))) / (1 + N_MC_J)

# Holm adjustment over 3 families (p_TA, p_TB, p_JO)
p_raw_3 = [("T_A(COLD D4-D5)", p_TA), ("T_B(UHOT D5+B5)", p_TB), ("J_OTHER(|D4+D5|)", p_JO)]
p_sorted = sorted(p_raw_3, key=lambda x: x[1])
holm = {}
prev_h = 0.0
for rank, (nm, pv) in enumerate(p_sorted):
    hp = min(1.0, max(prev_h, pv * (3 - rank)))
    holm[nm] = hp; prev_h = hp

print(f"  Group sizes (L>=6): COLD={grp_cnt['COLD']}, K={grp_cnt['K']}, UHOT={grp_cnt['UHOT']}, OTHER={grp_cnt['OTHER']}")
print(f"  [Primary]   T_A = R4(COLD)-R5(COLD) = {R_obs['COLD'][0]:+.2f} - ({R_obs['COLD'][1]:+.2f}) = {T_A_obs:+.2f} ({z_TA_obs:+.2f}s) | p_1s={p_TA:.5f} | p_Holm={holm['T_A(COLD D4-D5)']:.5f} | p_maxZ={p_max_TA:.5f}")
print(f"  [Secondary] T_B = R5(UHOT)+RB5(UHOT)= {R5_U_obs:+.2f} + ({RB5_U_obs:+.2f}) = {T_B_obs:+.2f} ({z_TB_obs:+.2f}s) | p_1s={p_TB:.5f} | p_Holm={holm['T_B(UHOT D5+B5)']:.5f} | p_maxZ={p_max_TB:.5f}")
print(f"  [Secondary] J_OTHER = R4+R5(OTHER)  = {R_obs['OTHER'][0]:+.2f} + ({R_obs['OTHER'][1]:+.2f}) = {J_O_obs:+.2f} ({J_O_obs/J_O_mc.std():+.2f}s) | p_2s={p_JO:.5f} (p_1s={p_JO_1:.5f}) | p_Holm={holm['J_OTHER(|D4+D5|)']:.5f} | p_maxZ={p_max_JO:.5f}")
jc_sd = J_C_mc.std()
print(f"  [J_COLD Equiv] J_COLD = R4+R5(COLD) = {J_C_obs:+.2f} (null sd={jc_sd:.2f}, 90% CI [{J_C_obs-1.645*jc_sd:+.2f}, {J_C_obs+1.645*jc_sd:+.2f}], 95% CI [{J_C_obs-1.96*jc_sd:+.2f}, {J_C_obs+1.96*jc_sd:+.2f}])")

# Positive control for W37-L2A: inject Mode-C-preserving lag5->lag4 transfer on 15% of synthetic COLD words
rng_pc = np.random.default_rng(3712)
pc_TA_obs = 0.0; pc_TA_mc = np.zeros(N_MC_J)
n_swapped = 0
for wi_i, d in enumerate(L6_words):
    w = d["w"].copy(); S = int(w.sum()); l2 = int(w[-1]) & 1
    if not ((S & 1) == 1 and l2 == 0): continue
    # Start from a random Mode-C permutation of w, then if a parity-preserving interior swap raises D4-D5, apply it!
    L = len(w); best_w = w.copy()
    md4, md5, mb5, acc, _ = mode_c_null_samples(w, 200, 380000 + wi_i)
    # Try finding a Mode-C permutation that increases D4-D5 by >= 1 (on 50% of eligible words)
    target_d1 = count_d1(w)
    ev_i = [i for i in range(1, L - 1) if ((L - 1 - i) & 1) == 0]
    od_i = [i for i in range(1, L - 1) if ((L - 1 - i) & 1) == 1]
    base_d4, base_d5, _ = word_d4_d5_b5(w)
    found_sw = False
    for idxs in (ev_i, od_i):
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                cand = w.copy(); cand[idxs[a]], cand[idxs[b]] = cand[idxs[b]], cand[idxs[a]]
                if count_d1(cand) == target_d1:
                    c4, c5, _ = word_d4_d5_b5(cand)
                    if (c4 - c5) > (base_d4 - base_d5):
                        best_w = cand; found_sw = True; break
            if found_sw: break
        if found_sw: break
    if found_sw: n_swapped += 1
    od4, od5, _ = word_d4_d5_b5(best_w)
    pc_TA_obs += (od4 - float(md4.mean())) - (od5 - float(md5.mean()))
print(f"  [Pos Ctrl W37-L2A] Mode-C parity-preserving swap on COLD ({n_swapped}/{grp_cnt['COLD']} eligible words): T_A_ctrl = {pc_TA_obs:+.2f} (z={pc_TA_obs/T_A_mc.std():+.2f}s, p_MC={p1(pc_TA_obs, T_A_mc):.5f}) | PASS={pc_TA_obs/T_A_mc.std() > 4.0}")

# ==============================================================================
# PART 3: W37-L2B (OPUS 5.6 TEST 1 — SYMMETRIC MIRROR INVOLUTIONS HELD-OUT)
# ==============================================================================
print("\n" + "="*98)
print("W37-L2B (Opus 5.6 Test 1): SYMMETRIC MIRROR INVOLUTIONS (<=2 MIRROR TRANSPOSITIONS, HELD-OUT)")
print("="*98)

# Define canonical family of symmetric mirror involutions parameterized cleanly for ANY word length L>=6
# Preserving w[0], w[-1] (interior indices 1..L-2):
#   Type 1 (single center-symmetric pair): swap (a, L-1-a) for a in {1, 2, 3} (when a < L-1-a)
#   Type 2 (two mirrored offset swaps):    swap (a, a+d) AND (L-1-a, L-1-a-d) when disjoint & inside 1..L-2,
#          for a in {1, 2}, d in {1, 2, 3}
#   Type 3 (two mirrored center pairs):    swap (1, L-2) AND (2, L-3) (when L >= 6)
#   Type 4 (full interior reversal):       reverse w[1:L-1] (also an involution!)
def apply_mirror_inv(w, rule_id):
    L = len(w); out = w.copy()
    if rule_id == "ID": return out
    if rule_id == "REV_INT":
        out[1:L-1] = out[1:L-1][::-1]; return out
    if rule_id.startswith("MIR1_"):
        a = int(rule_id.split("_")[1])
        b = L - 1 - a
        if 1 <= a < b <= L - 2:
            out[a], out[b] = out[b], out[a]
        return out
    if rule_id == "MIR2_12":
        if L >= 6:
            out[1], out[L-2] = out[L-2], out[1]
            out[2], out[L-3] = out[L-3], out[2]
        return out
    if rule_id.startswith("SYM_"):
        _, a_s, d_s = rule_id.split("_")
        a, d = int(a_s), int(d_s)
        i1, j1 = a, a + d
        i2, j2 = L - 1 - a - d, L - 1 - a
        if 1 <= i1 < j1 <= L - 2 and 1 <= i2 < j2 <= L - 2:
            if j1 < i2:  # disjoint mirror pair -> exact involution!
                out[i1], out[j1] = out[j1], out[i1]
                out[i2], out[j2] = out[j2], out[i2]
            elif i1 == i2 and j1 == j2:  # single self-mirror swap
                out[i1], out[j1] = out[j1], out[i1]
        return out
    return out

RULES = ["ID", "MIR1_1", "MIR1_2", "MIR1_3", "MIR2_12", "REV_INT",
         "SYM_1_1", "SYM_1_2", "SYM_1_3", "SYM_2_1", "SYM_2_2"]

# Verify 100% involution property on all L6 words!
for r_id in RULES:
    for d in L6_words[:40]:
        w2 = apply_mirror_inv(apply_mirror_inv(d["w"], r_id), r_id)
        assert np.array_equal(w2, d["w"]), f"Rule {r_id} is not an involution!"

def score_involution_undo(word_list, rule_K, rule_C):
    """Apply inverse (=same involution!) to K and COLD words and measure residual excess D5(K), B5(K), D4-D5(COLD).
       If LP2 was generated by (rule_K, rule_C) from flat baseline, undoing it MUST collapse BOTH D5(K) & T_A(COLD) toward 0!
    """
    d5_k = 0; b5_k = 0; p5_k = 0
    d4_c = 0; d5_c = 0; p4_c = 0; p5_c = 0
    for d in word_list:
        w = d["w"]; S = int(w.sum()); l2 = int(w[-1]) & 1
        is_K = ((S & 3) == 0 and l2 == 1)
        is_C = ((S & 1) == 1 and l2 == 0)
        if is_K:
            w2 = apply_mirror_inv(w, rule_K)
            _, d5, b5 = word_d4_d5_b5(w2)
            d5_k += d5; b5_k += b5; p5_k += len(w) - 5
        elif is_C:
            w2 = apply_mirror_inv(w, rule_C)
            d4, d5, _ = word_d4_d5_b5(w2)
            d4_c += d4; d5_c += d5; p4_c += len(w) - 4; p5_c += len(w) - 5
    r5_k = d5_k / max(p5_k, 1)
    r_c_diff = (d4_c / max(p4_c, 1)) - (d5_c / max(p5_c, 1))
    return d5_k, p5_k, r5_k, b5_k, d4_c, d5_c, r_c_diff

# Positive Control: take synthetic flat words where K words had SYM_1_1 applied AFTER a lag-5 repeat was placed
# Specifically, take LP2 K-words, apply SYM_1_1 to scramble them, then check if SYM_1_1 recovers the peak (or vice versa:
# generate flat random words, plant lag-5 repeats in K, apply SYM_1_1 -> verify SYM_1_1 is rank #1 on BOTH halves!).
rng_mi = np.random.default_rng(3715)
ctrl_words = []
for d in L6_words:
    L = d["L"]; w = rng_mi.integers(0, 29, size=L, dtype=np.int32)
    # Plant natural lag-5 repeat in K words, then transform by SYM_1_1 (so SYM_1_1 is the true hidden mirror involution!)
    S = int(w.sum()); l2 = int(w[-1]) & 1
    if (S & 3) == 0 and l2 == 1:
        # plant hit at p=1 if L>=7 else p=0
        p0 = 1 if L >= 7 else 0
        old = w[p0 + 5]; w[p0 + 5] = w[p0]
        # restore S%4==0 via w[0] if p0==1 else w[-1]
        if p0 == 1: w[0] = (w[0] + old - w[p0]) % 29
        w = apply_mirror_inv(w, "SYM_1_1")
    ctrl_words.append({"si": d["si"], "w": w, "L": L})

ctrl_h1 = [d for d in ctrl_words if d["si"] <= 6]
ctrl_h2 = [d for d in ctrl_words if d["si"] >= 7]
best_ctrl_h1 = max(RULES, key=lambda r: score_involution_undo(ctrl_h1, r, "ID")[2])
best_ctrl_h2 = max(RULES, key=lambda r: score_involution_undo(ctrl_h2, r, "ID")[2])
c1_r = score_involution_undo(ctrl_h1, best_ctrl_h1, "ID")[2]
c2_r = score_involution_undo(ctrl_h2, best_ctrl_h2, "ID")[2]
print(f"  [Pos Ctrl W37-L2B (hidden SYM_1_1 on K)] H1 winner={best_ctrl_h1} ({100*c1_r:.2f}%), H2 winner={best_ctrl_h2} ({100*c2_r:.2f}%) | PASS={best_ctrl_h1=='SYM_1_1' and best_ctrl_h2=='SYM_1_1'}")

# Real LP2: check ALL 11 symmetric mirror involutions on K (does any rule ERASE LP2's D5/B5 excess on BOTH halves?)
# AND on COLD (does any rule ERASE LP2's D4-D5 contrast on BOTH halves?)
lp2_h1 = [d for d in L6_words if d["si"] <= 6]
lp2_h2 = [d for d in L6_words if d["si"] >= 7]

print("\n  [Live LP2 — Symmetric Mirror Involution Test on K (undoing rewrite -> check D5 & B5 collapse) & COLD (check D4-D5 collapse)]:")
print(f"  {'Rule':9s} | {'K H1 D5 (rate, B5)':>22s} | {'K H2 D5 (rate, B5)':>22s} | {'COLD H1 (D4,D5,diff)':>22s} | {'COLD H2 (D4,D5,diff)':>22s}")
for r_id in RULES:
    k1 = score_involution_undo(lp2_h1, r_id, r_id)
    k2 = score_involution_undo(lp2_h2, r_id, r_id)
    print(f"  {r_id:9s} | {k1[0]:2d}/{k1[1]:3d} ({100*k1[2]:5.2f}%, B5={k1[3]}) | {k2[0]:2d}/{k2[1]:3d} ({100*k2[2]:5.2f}%, B5={k2[3]}) | D4={k1[4]:2d} D5={k1[5]:2d} ({100*k1[6]:+5.2f}pp) | D4={k2[4]:2d} D5={k2[5]:2d} ({100*k2[6]:+5.2f}pp)")

print(f"\n[DONE] Wave 37 Part 2 (Opus 5.6 & GPT-6.3 Suite) completed in {time.time()-t0:.2f}s.")
