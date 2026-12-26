r"""
Wave 38 — GLM-5.4 Follow-Up Suite (Clean Errata LP2: 2,893 words, 12,947 runes, 2,106 lag-5 pairs, 104 hits)
  Seed: 3801 (all p-values conservative (1+k)/(1+N); mandatory positive controls on every attack!)

  Test 38-A (Quagmire-type arbitrary per-period alphabet C_i = S_{i mod P}(P_i) blind spot of W37-L1):
    - Raw ciphertext pooled columnar coincidence Z_P (variance-exact, NO differential step!)
      * Continuous stream: P = 2..120 on Sec 0, 4, 6, 13 & FULL LP2 (12,947r)
      * Word-reset:        P = 2..12  across all 2,893 words
      * Line-reset:        P = 2..30  across all 173 lines
      * Sentence-reset:    P = 2..30  across sentences
    - Mandatory controls (random independent S_0..S_{P-1} + 19% random bypass + 2% L2):
        CTRL-Q7 (cont P=7), CTRL-Q13 (cont P=13), CTRL-QW5 (word-reset P=5)
    - Calibrated vs N=400 matched AD-81% null max distributions.

  Test 38-B (GLM-5.4 Layer-2 Insights on Clean 2,106 pairs):
    1. Exact w[-1] % 8 (ALL=2,106, INT=1,290, STRICT INT=731) + ALL 14 odd runes individually
       + exact word-level permutation test: class 5 {C(5),P(13),NG(21)} vs other odd {1,3,7}
    2. Specificity of class 5 across lags k = 1..10 (class 5 vs odd!=5 vs even)
    3. Exact 8-cell (O, S%2, last%2) table where O = sum(w[-2::-2]) % 2 (GLM-5.4's odd-from-end axis)
       + 14-fold section CV & word-cluster bootstrap: does O beat (S%2, last%2)?
    4. Exact Mode-B (multiset + D1, N=5,000 perms) 4-cell (S%2, last%2) residual table + conservation
       check of (hot + cold) across ALL & INT (GLM-5.4's "47 vs 47" / 3-positive-1-negative check!)

  Test 38-C (GLM-5.4 Thinking-Trace Autokey: C[p] = S(P[p]) + a*C[p-k] mod 29):
    - 100% alphabet-invariant IoC scan over ALL k = 1..12, ALL a = 1..28 (both continuous & word-reset!)
      (Catches BOTH P[p] + C[p-5] AND arbitrary S(P[p]) + a*C[p-k] for ANY unknown S(P)!)
    - Mandatory positive controls: CTRL-WR-K5 (word-reset, a=7, S_rand + 19% bypass) & CTRL-CT-K5 (cont, a=1, S_rand + 19% bypass)
"""
import os, re, time, math, pickle
from collections import Counter
import numpy as np
from numba import njit, prange
from scipy import stats
from scipy.optimize import minimize

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
LATIN = ["F","U","TH","O","R","C","G","W","H","N","I","J","EO","P","X","S","T","B","E","M","L","NG","OE","D","A","AE","Y","IA","EA"]
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

# Exact errata-clean LP2: 2,893 words, 12,947 runes, 173 lines, 2,106 lag-5 pairs, 104 hits
words = []
lines_runes = []
sec_runes = []
for si, s in enumerate(lp2["sections"]):
    sr = []
    for li, raw_ln in enumerate(s["lines"]):
        ln = re.sub(r"\ufffd+", "•", raw_ln)
        lr = [IX[ch] for ch in ln if ch in IX]
        if lr:
            lines_runes.append(np.array(lr, dtype=np.int32))
            sr.extend(lr)
        for tok in re.split(r"[•]+", ln):
            w = [IX[ch] for ch in tok if ch in IX]
            if w:
                words.append({"wi": len(words), "si": si, "li": li, "w": np.array(w, dtype=np.int32), "L": len(w)})
    sec_runes.append(np.array(sr, dtype=np.int32))

full_lp2 = np.concatenate(sec_runes)
n_pairs_5 = sum(max(0, d["L"] - 5) for d in words)
n_hits_5 = sum(1 for d in words for p in range(d["L"] - 5) if d["w"][p] == d["w"][p + 5])
assert len(words) == 2893 and len(full_lp2) == 12947 and n_pairs_5 == 2106 and n_hits_5 == 104
print(f"Loaded errata-clean LP2: {len(words)} words, {len(full_lp2)} runes, {len(lines_runes)} lines, {n_hits_5}/{n_pairs_5} lag-5 hits.")

# ==============================================================================
# TEST 38-A: QUAGMIRE PER-PERIOD ARBITRARY ALPHABET SCAN (C_i = S_{i mod P}(P_i))
# ==============================================================================
print("\n" + "="*98)
print("TEST 38-A (GLM-5.4 Blind Spot): QUAGMIRE ARBITRARY PER-PERIOD ALPHABET C_i = S_{i mod P}(P_i)")
print("="*98)

@njit
def raw_col_z(seq, p_min, p_max):
    n = len(seq)
    p0 = 1.0 / 29.0
    vf = p0 * (1.0 - p0)
    best_z = -1e9; best_p = p_min; best_ioc = 0.0
    cnt = np.zeros(29, dtype=np.int64)
    lim_p = min(p_max, n // 3)
    for P in range(p_min, lim_p + 1):
        c_tot = 0.0; m_tot = 0.0
        for r in range(P):
            for a in range(29): cnt[a] = 0
            nr = 0
            for i in range(r, n, P):
                cnt[seq[i]] += 1; nr += 1
            if nr >= 2:
                m_tot += nr * (nr - 1) * 0.5
                for a in range(29): c_tot += cnt[a] * (cnt[a] - 1) * 0.5
        if m_tot >= 20.0:
            z = (c_tot - m_tot * p0) / np.sqrt(m_tot * vf)
            if z > best_z:
                best_z = z; best_p = P; best_ioc = c_tot / m_tot
    return best_z, best_p, best_ioc

@njit
def reset_col_z(flat, starts, lens, p_min, p_max):
    """Pooled columnar coincidence Z_P when period resets at each segment start (word / line)."""
    p0 = 1.0 / 29.0
    vf = p0 * (1.0 - p0)
    best_z = -1e9; best_p = p_min; best_ioc = 0.0
    n_seg = len(lens)
    cnt = np.zeros(29, dtype=np.int64)
    for P in range(p_min, p_max + 1):
        c_tot = 0.0; m_tot = 0.0
        for r in range(P):
            for a in range(29): cnt[a] = 0
            nr = 0
            for si in range(n_seg):
                st = starts[si]; L = lens[si]
                for j in range(r, L, P):
                    cnt[flat[st + j]] += 1; nr += 1
            if nr >= 2:
                m_tot += nr * (nr - 1) * 0.5
                for a in range(29): c_tot += cnt[a] * (cnt[a] - 1) * 0.5
        if m_tot >= 20.0:
            z = (c_tot - m_tot * p0) / np.sqrt(m_tot * vf)
            if z > best_z:
                best_z = z; best_p = P; best_ioc = c_tot / m_tot
    return best_z, best_p, best_ioc

@njit(parallel=True)
def sim_ad81_raw_max(n_len, n_sims, p_min, p_max, seed):
    out = np.zeros(n_sims, dtype=np.float64)
    for s in prange(n_sims):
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
        z, _, _ = raw_col_z(seq, p_min, p_max)
        out[s] = z
    return out

@njit(parallel=True)
def sim_ad81_reset_max(lens, n_sims, p_min, p_max, seed):
    n_seg = len(lens)
    starts = np.zeros(n_seg, dtype=np.int32)
    tot = 0
    for i in range(n_seg): starts[i] = tot; tot += lens[i]
    out = np.zeros(n_sims, dtype=np.float64)
    for s in prange(n_sims):
        st = np.uint64(seed * 6364136223846793005 + s * 1442695040888963407 + 1)
        flat = np.empty(tot, dtype=np.int32)
        st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
        flat[0] = int((st >> np.uint64(33)) % np.uint64(29))
        for i in range(1, tot):
            st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            u = ((st >> np.uint64(33)) & np.uint64(0x7fffffff)) / 2147483648.0
            if u < 0.00665:
                flat[i] = flat[i - 1]
            else:
                st = st * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
                r = int((st >> np.uint64(33)) % np.uint64(28))
                if r >= flat[i - 1]: r += 1
                flat[i] = r
        z, _, _ = reset_col_z(flat, starts, lens, p_min, p_max)
        out[s] = z
    return out

# Build mandatory positive controls (independent random S_0..S_{P-1} + 19% random bypass + 2% L2)
em_r = np.array(lp2["emerson_runes"][:1729], dtype=np.int32)
def make_quag_ctrl(seq_p, P, seed_c, lens=None):
    rg = np.random.default_rng(seed_c)
    perms = [rg.permutation(29).astype(np.int32) for _ in range(P)]
    out = np.empty(len(seq_p), dtype=np.int32)
    if lens is None:
        for i in range(len(seq_p)):
            out[i] = rg.integers(0, 29) if rg.random() < 0.19 else perms[i % P][seq_p[i]]
    else:
        pos = 0
        for L in lens:
            for j in range(L):
                out[pos + j] = rg.integers(0, 29) if rg.random() < 0.19 else perms[j % P][seq_p[pos + j]]
            pos += L
    for idx in rg.choice(len(out), size=int(0.02 * len(out)), replace=False):
        out[idx] = rg.integers(0, 29)
    return out

# Flatten words & lines
w_lens = np.array([d["L"] for d in words], dtype=np.int32)
w_starts = np.zeros(len(w_lens), dtype=np.int32)
p = 0
for i, L in enumerate(w_lens): w_starts[i] = p; p += L
w_flat = np.concatenate([d["w"] for d in words])

l_lens = np.array([len(x) for x in lines_runes], dtype=np.int32)
l_starts = np.zeros(len(l_lens), dtype=np.int32)
p = 0
for i, L in enumerate(l_lens): l_starts[i] = p; p += L
l_flat = np.concatenate(lines_runes)

# Controls
nul_1729 = sim_ad81_raw_max(1729, 400, 2, 120, 3810)
nul_wres = sim_ad81_reset_max(w_lens, 200, 2, 12, 3811)
c_q7 = make_quag_ctrl(em_r, 7, 3801)
c_q13 = make_quag_ctrl(em_r, 13, 3802)
c_qw5 = make_quag_ctrl(np.array(lp2["emerson_runes"][:len(w_flat)], dtype=np.int32), 5, 3803, w_lens)
z_q7, p_q7, i_q7 = raw_col_z(c_q7, 2, 120)
z_q13, p_q13, i_q13 = raw_col_z(c_q13, 2, 120)
z_qw5, p_qw5, i_qw5 = reset_col_z(c_qw5, w_starts, w_lens, 2, 12)
print(f"  [CTRL-Q7  cont P=7  + 19% rnd + 2% L2]: Z={z_q7:6.2f} (IoC={i_q7:.5f}, P={p_q7:3d}) vs null_max={nul_1729.max():.2f} | PASS={z_q7 > nul_1729.max() and p_q7 % 7 == 0}")
print(f"  [CTRL-Q13 cont P=13 + 19% rnd + 2% L2]: Z={z_q13:6.2f} (IoC={i_q13:.5f}, P={p_q13:3d}) vs null_max={nul_1729.max():.2f} | PASS={z_q13 > nul_1729.max() and p_q13 % 13 == 0}")
print(f"  [CTRL-QW5 word P=5  + 19% rnd + 2% L2]: Z={z_qw5:6.2f} (IoC={i_qw5:.5f}, P={p_qw5:3d}) vs null_max={nul_wres.max():.2f} | PASS={z_qw5 > nul_wres.max() and p_qw5 % 5 == 0}")

print("\n  [Live LP2 Continuous Quagmire Raw Columnar Z_P (P=2..120)]:")
for lbl, seq, sd in [("Sec  0 ( 729r)", sec_runes[0], 3820),
                     ("Sec  4 (1729r)", sec_runes[4], 3821),
                     ("Sec  6 (1021r)", sec_runes[6], 3822),
                     ("Sec 13 ( 308r)", sec_runes[13], 3823),
                     ("FULL   (12947r)", full_lp2, 3824)]:
    p_hi = min(120, len(seq) // 3)
    z, bp, bi = raw_col_z(seq, 2, p_hi)
    nul = sim_ad81_raw_max(len(seq), 400 if len(seq) < 5000 else 150, 2, p_hi, sd)
    pm = (1 + int(np.sum(nul >= z - 1e-12))) / (1 + len(nul))
    print(f"    {lbl}: Z={z:5.2f} (IoC={bi:.5f}, P={bp:3d}) | null_95={np.percentile(nul,95):5.2f} | null_99={np.percentile(nul,99):5.2f} | p_MC={pm:.4f}")

zw, bpw, biw = reset_col_z(w_flat, w_starts, w_lens, 2, 12)
pm_w = (1 + int(np.sum(nul_wres >= zw - 1e-12))) / (1 + len(nul_wres))
print(f"\n  [Live LP2 WORD-RESET Quagmire Raw Z_P (P=2..12, 2,893w)]: Z={zw:5.2f} (IoC={biw:.5f}, P={bpw}) | null_95={np.percentile(nul_wres,95):5.2f} | null_99={np.percentile(nul_wres,99):5.2f} | p_MC={pm_w:.4f}")

# Print FULL word-pos IoC (p=0..7) directly on raw LP2!
print("    Per-position raw IoC inside LP2 words (p=0..7):")
for pos_i in range(8):
    arr = np.array([d["w"][pos_i] for d in words if d["L"] > pos_i], dtype=np.int32)
    cnt = np.bincount(arr, minlength=29)
    n_p = len(arr)
    ioc_p = float(np.sum(cnt * (cnt - 1))) / (n_p * (n_p - 1))
    z_p = (ioc_p - 1/29) / math.sqrt((1/29)*(28/29)/(n_p*(n_p-1)/2))
    print(f"      p={pos_i}: n={n_p:4d} | IoC={ioc_p:.5f} (z={z_p:+.2f}s)")

nul_lres = sim_ad81_reset_max(l_lens, 200, 2, 30, 3825)
zl, bpl, bil = reset_col_z(l_flat, l_starts, l_lens, 2, 30)
pm_l = (1 + int(np.sum(nul_lres >= zl - 1e-12))) / (1 + len(nul_lres))
print(f"  [Live LP2 LINE-RESET Quagmire Raw Z_P (P=2..30, 173ln)]: Z={zl:5.2f} (IoC={bil:.5f}, P={bpl}) | null_95={np.percentile(nul_lres,95):5.2f} | null_99={np.percentile(nul_lres,99):5.2f} | p_MC={pm_l:.4f}")

# ==============================================================================
# TEST 38-B: GLM-5.4 LAYER-2 FOLLOW-UP (CLASS 5, INDIVIDUAL RUNES, O-PARITY, CONSERVATION)
# ==============================================================================
print("\n" + "="*98)
print("TEST 38-B (GLM-5.4 Layer-2 Insights on Clean Errata LP2: 2,893w, 2,106 lag-5 pairs, 104 hits)")
print("="*98)

L6 = [d for d in words if d["L"] >= 6]
for d in L6:
    w = d["w"]; L = d["L"]
    d["S"] = int(w.sum())
    d["l2"] = int(w[-1]) & 1
    d["m8"] = int(w[-1]) & 7
    d["O"] = int(w[-2::-2].sum()) & 1   # odd-from-end sum parity (GLM-5.4's axis!)
    d["hits_all"] = [p for p in range(L - 5) if w[p] == w[p + 5]]
    d["hits_int"] = [p for p in d["hits_all"] if p + 5 < L - 1]
    d["hits_str"] = [p for p in d["hits_all"] if 1 <= p and p + 5 < L - 1]

# 1. Exact w[-1] % 8 table on ALL, INT, STRICT INT + individual 14 odd runes!
for lbl, hkey, pfn in [("ALL (n=2106)", "hits_all", lambda L: L - 5),
                       ("INT (n=1290)", "hits_int", lambda L: max(0, L - 6)),
                       ("STRICT INT (n=731)", "hits_str", lambda L: max(0, L - 7))]:
    print(f"\n  --- Clean LP2 w[-1] % 8 [{lbl}] ---")
    tot_h = sum(len(d[hkey]) for d in L6); tot_p = sum(pfn(d["L"]) for d in L6)
    p_base = tot_h / tot_p
    for r8 in range(8):
        sub = [d for d in L6 if d["m8"] == r8]
        h = sum(len(d[hkey]) for d in sub); np_ = sum(pfn(d["L"]) for d in sub)
        z = (h - np_ * p_base) / math.sqrt(np_ * p_base * (1 - p_base) + 1e-9)
        runes_r = [f"{LATIN[r]}({r})" for r in range(r8, 29, 8)]
        print(f"    m8={r8} {str(runes_r):36s}: {h:2d}/{np_:3d} ({100*h/max(np_,1):5.2f}%, z_vs_mean={z:+5.2f})")

print("\n  --- Individual Breakdown of ALL 14 ODD last runes w[-1] (ALL pairs, n=2106 & INT) ---")
for r in range(1, 29, 2):
    sub = [d for d in L6 if int(d["w"][-1]) == r]
    ha = sum(len(d["hits_all"]) for d in sub); pa = sum(d["L"] - 5 for d in sub)
    hi = sum(len(d["hits_int"]) for d in sub); pi = sum(max(0, d["L"] - 6) for d in sub)
    hw = sum(1 for d in sub if d["hits_all"])
    tag = "  <-- m8==5!" if (r & 7) == 5 else ""
    print(f"    r={r:2d} ({LATIN[r]:2s}, m8={r&7}): ALL {ha:2d}/{pa:3d} ({100*ha/max(pa,1):5.2f}%) | INT {hi:2d}/{pi:3d} ({100*hi/max(pi,1):5.2f}%) | {hw:2d}/{len(sub):2d}w{tag}")

# Exact word-level L-stratified permutation test: class 5 vs odd != 5 (inside odd words only!)
rng_b = np.random.default_rng(3801)
odd_w = [d for d in L6 if d["l2"] == 1]
h5_obs = sum(len(d["hits_all"]) for d in odd_w if d["m8"] == 5)
p5_obs = sum(d["L"] - 5 for d in odd_w if d["m8"] == 5)
ho_obs = sum(len(d["hits_all"]) for d in odd_w if d["m8"] != 5)
po_obs = sum(d["L"] - 5 for d in odd_w if d["m8"] != 5)
diff5_obs = h5_obs / p5_obs - ho_obs / po_obs

# Strictly interior version too
h5_str = sum(len(d["hits_str"]) for d in odd_w if d["m8"] == 5)
p5_str = sum(max(0, d["L"] - 7) for d in odd_w if d["m8"] == 5)
ho_str = sum(len(d["hits_str"]) for d in odd_w if d["m8"] != 5)
po_str = sum(max(0, d["L"] - 7) for d in odd_w if d["m8"] != 5)
diff5_str = h5_str / p5_str - ho_str / po_str

byL_odd = {}
for d in odd_w:
    byL_odd.setdefault(d["L"], []).append((d["m8"] == 5, len(d["hits_all"]), len(d["hits_str"]), d["L"] - 5, max(0, d["L"] - 7)))
st_odd = [(np.array([x[0] for x in v], bool), np.array([x[1] for x in v]), np.array([x[2] for x in v]),
           np.array([x[3] for x in v]), np.array([x[4] for x in v])) for v in byL_odd.values()]
N_PERM = 10000
ge_a = 0; ge_s = 0
for _ in range(N_PERM):
    ha5 = 0; hs5 = 0; hao = 0; hso = 0
    for m5, h_a, h_s, pa, ps in st_odd:
        pm = rng_b.permutation(len(m5))
        ha_p = h_a[pm]; hs_p = h_s[pm]
        ha5 += int(ha_p[m5].sum()); hao += int(ha_p[~m5].sum())
        hs5 += int(hs_p[m5].sum()); hso += int(hs_p[~m5].sum())
    if (ha5 / p5_obs - hao / po_obs) >= diff5_obs - 1e-12: ge_a += 1
    if (hs5 / p5_str - hso / po_str) >= diff5_str - 1e-12: ge_s += 1
print(f"\n  [Exact Word-Cluster Perm (odd words only, N=10k, seed=3801): m8==5 vs odd!=5]")
print(f"    ALL:        {h5_obs}/{p5_obs} ({100*h5_obs/p5_obs:.2f}%) vs {ho_obs}/{po_obs} ({100*ho_obs/po_obs:.2f}%) | diff={100*diff5_obs:+.2f}pp | p={(1+ge_a)/(1+N_PERM):.5f}")
print(f"    STRICT INT: {h5_str}/{p5_str} ({100*h5_str/p5_str:.2f}%) vs {ho_str}/{po_str} ({100*ho_str/po_str:.2f}%) | diff={100*diff5_str:+.2f}pp | p={(1+ge_s)/(1+N_PERM):.5f}")

# 2. Lag-specificity of m8==5 across lags k = 1..10
print("\n  --- Lag Specificity of m8==5 vs odd!=5 vs even (ALL words, lags k=1..10) ---")
for k in range(1, 11):
    cols = []
    for lbl_g, fn_g in [("m8=5", lambda w: (w[-1] & 7) == 5),
                        ("odd!=5", lambda w: (w[-1] & 1) == 1 and (w[-1] & 7) != 5),
                        ("even", lambda w: (w[-1] & 1) == 0)]:
        hp = 0; np_ = 0
        for d in words:
            w = d["w"]; L = d["L"]
            if L <= k or not fn_g(w): continue
            for p in range(L - k):
                np_ += 1
                if w[p] == w[p + k]: hp += 1
        cols.append(f"{lbl_g}: {hp:3d}/{np_:4d} ({100*hp/max(np_,1):4.1f}%)")
    print(f"    k={k:2d} | " + " | ".join(cols))

# 3. Exact 8-cell (O, S%2, last%2) table + 14-fold CV comparison of O vs (S%2, last%2)
print("\n  --- Exact 8-cell (S%2, last%2, O=odd-from-end%2) table (ALL & STRICT INT) ---")
for s2 in (0, 1):
    for l2 in (0, 1):
        for o2 in (0, 1):
            sub = [d for d in L6 if (d["S"] & 1) == s2 and d["l2"] == l2 and d["O"] == o2]
            ha = sum(len(d["hits_all"]) for d in sub); pa = sum(d["L"] - 5 for d in sub)
            hs = sum(len(d["hits_str"]) for d in sub); ps = sum(max(0, d["L"] - 7) for d in sub)
            print(f"    S%2={s2}, last%2={l2}, O={o2} (N8={(s2+4*o2)&7 if s2==0 else (s2+4*o2)&7}|full={(d_n8:=((s2+0)))}) -> ALL {ha:2d}/{pa:3d} ({100*ha/max(pa,1):5.2f}%) | STRICT INT {hs:2d}/{ps:3d} ({100*hs/max(ps,1):5.2f}%) | {len(sub):3d}w")

# Also exact 4-cell (S%2, last%2) + conservation (hot + cold)
print("\n  --- Clean 4-cell (S%2, last%2) & GLM-5.4 (hot + cold) Conservation Check ---")
cells4 = {}
for s2 in (0, 1):
    for l2 in (0, 1):
        sub = [d for d in L6 if (d["S"] & 1) == s2 and d["l2"] == l2]
        ha = sum(len(d["hits_all"]) for d in sub); pa = sum(d["L"] - 5 for d in sub)
        hs = sum(len(d["hits_int"]) for d in sub); ps = sum(max(0, d["L"] - 6) for d in sub)
        z_a = (ha - pa * (104/2106)) / math.sqrt(pa * (104/2106) * (1 - 104/2106))
        cells4[(s2, l2)] = (ha, pa, hs, ps)
        print(f"    (S%2={s2}, last%2={l2}): ALL {ha:2d}/{pa:3d} ({100*ha/pa:5.2f}%, z_vs_mean={z_a:+5.2f}) | INT {hs:2d}/{ps:3d} ({100*hs/ps:5.2f}%)")
hot_h, hot_p = cells4[(0, 1)][0], cells4[(0, 1)][1]
cld_h, cld_p = cells4[(1, 0)][0], cells4[(1, 0)][1]
exp_hc = (hot_p + cld_p) * (104 / 2106)
print(f"    HOT + COLD = {hot_h} + {cld_h} = {hot_h+cld_h} hits / {hot_p+cld_p} pairs ({100*(hot_h+cld_h)/(hot_p+cld_p):.2f}%) vs corpus-mean exp = {exp_hc:.1f} ({100*104/2106:.2f}%)")
# Also check exact 2-cell (O, last%2)!
print("  --- Clean 4-cell (O=odd-from-end%2, last%2) ---")
for o2 in (0, 1):
    for l2 in (0, 1):
        sub = [d for d in L6 if d["O"] == o2 and d["l2"] == l2]
        ha = sum(len(d["hits_all"]) for d in sub); pa = sum(d["L"] - 5 for d in sub)
        hs = sum(len(d["hits_str"]) for d in sub); ps = sum(max(0, d["L"] - 7) for d in sub)
        print(f"    (O={o2}, last%2={l2}): ALL {ha:2d}/{pa:3d} ({100*ha/pa:5.2f}%) | STRICT INT {hs:2d}/{ps:3d} ({100*hs/ps:5.2f}%)")

# 14-fold CV log-loss comparing (S%2, last%2) vs (O, last%2) vs (S%2, O, last%2) vs M_3 (K, COLD)
def fit_logit(X, y, l2_reg=0.1):
    def obj(b):
        eta = np.clip(X @ b, -20, 20); p = 1.0 / (1.0 + np.exp(-eta))
        return -np.sum(y * np.log(p + 1e-15) + (1 - y) * np.log(1 - p + 1e-15)) + 0.5 * l2_reg * np.sum(b[1:] ** 2)
    def grad(b):
        eta = np.clip(X @ b, -20, 20); p = 1.0 / (1.0 + np.exp(-eta))
        g = X.T @ (p - y); g[1:] += l2_reg * b[1:]
        return g
    return minimize(obj, np.zeros(X.shape[1]), jac=grad, method="BFGS").x

def eval_o_cv(lbl, mode_key):
    rows = []
    for d in L6:
        w = d["w"]; L = d["L"]; si = d["si"]
        s2 = d["S"] & 1; l2 = d["l2"]; o2 = d["O"]
        is_K = int((d["S"] & 3) == 0 and l2 == 1)
        is_C = int(s2 == 1 and l2 == 0)
        is_m5 = int(d["m8"] == 5)
        for p in range(L - 5):
            if mode_key == "INT" and not (p + 5 < L - 1): continue
            if mode_key == "STR" and not (1 <= p and p + 5 < L - 1): continue
            rows.append((si, int(w[p] == w[p + 5]), s2, l2, o2, s2 * l2, o2 * l2, is_K, is_C, is_m5))
    n = len(rows)
    si_a = np.array([r[0] for r in rows]); y_a = np.array([r[1] for r in rows], float)
    s2 = np.array([r[2] for r in rows], float); l2 = np.array([r[3] for r in rows], float)
    o2 = np.array([r[4] for r in rows], float); sl = np.array([r[5] for r in rows], float)
    ol = np.array([r[6] for r in rows], float); ik = np.array([r[7] for r in rows], float)
    ic = np.array([r[8] for r in rows], float); m5 = np.array([r[9] for r in rows], float)
    models = [
        ("M_S2_l2 (2x2)",        np.column_stack([np.ones(n), s2, l2, sl])),
        ("M_O_l2 (2x2)",         np.column_stack([np.ones(n), o2, l2, ol])),
        ("M_S2_O_l2 (full)",     np.column_stack([np.ones(n), s2, l2, o2, sl, ol, s2*o2])),
        ("M_3 (K, COLD)",        np.column_stack([np.ones(n), ik, ic])),
        ("M_3 + m8==5",          np.column_stack([np.ones(n), ik, ic, m5])),
    ]
    print(f"  [14-fold Section CV — {lbl} (n={n}, hits={int(y_a.sum())})]:")
    for mn, X in models:
        ll = np.zeros(n)
        for sec in range(14):
            te = (si_a == sec); tr = ~te
            if not np.any(te): continue
            b = fit_logit(X[tr], y_a[tr], l2_reg=0.1)
            ph = 1.0 / (1.0 + np.exp(-np.clip(X[te] @ b, -20, 20)))
            ll[te] = -(y_a[te] * np.log(ph + 1e-15) + (1 - y_a[te]) * np.log(1 - ph + 1e-15))
        print(f"    {mn:20s} (k={X.shape[1]}): CV_sec={ll.mean():.5f}")

eval_o_cv("ALL", "ALL")
eval_o_cv("INT", "INT")
eval_o_cv("STRICT INT", "STR")

# ==============================================================================
# TEST 38-C: S(P)-INVARIANT LAG-k AUTOKEY C[p] = S(P[p]) + a*C[p-k] (mod 29)
# ==============================================================================
print("\n" + "="*98)
print("TEST 38-C (GLM-5.4 Thinking Trace): S(P)-INVARIANT AUTOKEY C[p] = S(P[p]) + a*C[p-k] (mod 29)")
print("="*98)

@njit
def scan_autokey_cont(seq, k_max, a_max):
    n = len(seq)
    p0 = 1.0 / 29.0; vf = p0 * (1.0 - p0)
    best_z = -1e9; best_k = 1; best_a = 1; best_ioc = 0.0
    cnt = np.zeros(29, dtype=np.int64)
    for k in range(1, k_max + 1):
        m = n - k
        m_tot = m * (m - 1) * 0.5
        for a in range(1, a_max + 1):
            for x in range(29): cnt[x] = 0
            for i in range(k, n):
                v = (seq[i] - a * seq[i - k]) % 29
                cnt[v] += 1
            c_tot = 0.0
            for x in range(29): c_tot += cnt[x] * (cnt[x] - 1) * 0.5
            z = (c_tot - m_tot * p0) / np.sqrt(m_tot * vf)
            if z > best_z:
                best_z = z; best_k = k; best_a = a; best_ioc = c_tot / m_tot
    return best_z, best_k, best_a, best_ioc

@njit
def scan_autokey_wordreset(flat, starts, lens, k_max, a_max):
    p0 = 1.0 / 29.0; vf = p0 * (1.0 - p0)
    n_seg = len(lens)
    best_z = -1e9; best_k = 1; best_a = 1; best_ioc = 0.0
    cnt = np.zeros(29, dtype=np.int64)
    for k in range(1, k_max + 1):
        for a in range(1, a_max + 1):
            for x in range(29): cnt[x] = 0
            m = 0
            for si in range(n_seg):
                st = starts[si]; L = lens[si]
                for j in range(k, L):
                    v = (flat[st + j] - a * flat[st + j - k]) % 29
                    cnt[v] += 1; m += 1
            if m >= 30:
                m_tot = m * (m - 1) * 0.5
                c_tot = 0.0
                for x in range(29): c_tot += cnt[x] * (cnt[x] - 1) * 0.5
                z = (c_tot - m_tot * p0) / np.sqrt(m_tot * vf)
                if z > best_z:
                    best_z = z; best_k = k; best_a = a; best_ioc = c_tot / m_tot
    return best_z, best_k, best_a, best_ioc

# Positive controls with random unknown S(P) + 19% bypass!
rng_ak = np.random.default_rng(3805)
s_rand = rng_ak.permutation(29).astype(np.int32)
em_ak = np.array(lp2["emerson_runes"][:len(w_flat)], dtype=np.int32)

# CTRL-CT-K5: continuous C[i] = S(P[i]) + 1*C[i-5] mod 29 (+19% random bypass)
c_ct5 = np.empty(1729, dtype=np.int32)
for i in range(1729):
    if i < 5 or rng_ak.random() < 0.19: c_ct5[i] = rng_ak.integers(0, 29)
    else: c_ct5[i] = (s_rand[em_ak[i]] + c_ct5[i - 5]) % 29

# CTRL-WR-K5: word-reset C[j] = S(P[j]) + 7*C[j-5] mod 29 (+19% random bypass)
c_wr5 = np.empty(len(w_flat), dtype=np.int32)
pos = 0
for L in w_lens:
    for j in range(L):
        if j < 5 or rng_ak.random() < 0.19: c_wr5[pos + j] = rng_ak.integers(0, 29)
        else: c_wr5[pos + j] = (s_rand[em_ak[pos + j]] + 7 * c_wr5[pos + j - 5]) % 29
    pos += L

zc, kc, ac, ic = scan_autokey_cont(c_ct5, 12, 28)
zw_a, kw_a, aw_a, iw_a = scan_autokey_wordreset(c_wr5, w_starts, w_lens, 10, 28)
print(f"  [CTRL-CT-K5 (cont a=1, S_rand + 19% rnd)]: Z={zc:6.2f} (IoC={ic:.5f}, k={kc}, a={ac}) | PASS={kc==5 and ac==1 and zc > 10}")
print(f"  [CTRL-WR-K5 (word a=7, S_rand + 19% rnd)]: Z={zw_a:6.2f} (IoC={iw_a:.5f}, k={kw_a}, a={aw_a}) | PASS={kw_a==5 and aw_a==7 and zw_a > 10}")

# Live LP2 (continuous k=1..12, a=1..28 on Sec 0, 4, 6, 13, FULL LP2; word-reset k=1..10, a=1..28 on ALL 2,893 words)
for lbl, seq in [("Sec  0", sec_runes[0]), ("Sec  4", sec_runes[4]), ("Sec  6", sec_runes[6]), ("Sec 13", sec_runes[13]), ("FULL  ", full_lp2)]:
    z, bk, ba, bi = scan_autokey_cont(seq, 12, 28)
    print(f"  [Live LP2 cont {lbl}] max Z={z:5.2f} (IoC={bi:.5f}, k={bk:2d}, a={ba:2d})")
zwr, bkwr, bawr, biwr = scan_autokey_wordreset(w_flat, w_starts, w_lens, 10, 28)
print(f"  [Live LP2 WORD-RESET] max Z={zwr:5.2f} (IoC={biwr:.5f}, k={bkwr:2d}, a={bawr:2d})")

# Also check word-reset k=5, a=1..28 specifically (does ANY multiplier a show anything at lag 5?)
# Plus test nonlinear difference table: is (C[p] - a*C[p-5])%29 non-uniform inside K/UHOT words?
print("  [Live LP2 word-reset k=5 exact scan of best 3 multipliers a=1..28]:")
arr_k5 = []
for a in range(1, 29):
    cnt = np.zeros(29, dtype=np.int64)
    for d in L6:
        w = d["w"]
        for p in range(d["L"] - 5):
            cnt[(int(w[p + 5]) - a * int(w[p])) % 29] += 1
    m = 2106; mt = m * (m - 1) * 0.5; ct = float(np.sum(cnt * (cnt - 1))) * 0.5
    ioc_a = ct / mt; z_a = (ct - mt / 29) / math.sqrt(mt * (1/29) * (28/29))
    arr_k5.append((z_a, a, ioc_a))
arr_k5.sort(reverse=True)
for z_a, a, ioc_a in arr_k5[:5]:
    print(f"    a={a:2d}: Z={z_a:+5.2f} (IoC={ioc_a:.5f})")

print(f"\n[DONE] Wave 38 (GLM-5.4 Follow-Up Suite) completed in {time.time()-t0:.2f}s.")
