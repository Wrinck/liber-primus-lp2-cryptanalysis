"""
Wave 33: Fundamental Point-3 Audit —
  (A) Exact statistical truth of D_86 (is min_gap=6 real? is gap_ac1=+0.379 outlier-driven or real drift?)
  (B) Full Cryptographic Indistinguishability Battery on LP2 (12,947 runes) vs 500 AD-81% Uniform Streams:
        1) Continuous lag-k coincidence spectrum (k = 2..100)
        2) Lossless compression (zlib, bz2, lzma) & Lempel-Ziv complexity
        3) Full FFT power spectrum (all 6,473 frequencies on raw C, C%2, C%4)
        4) Nonlinear Mutual Information I(C[t]; C[t-k]) for k = 1..15
        5) Word-boundary & cross-word nonlinear MI
  (C) Exact word-level anatomy of UHOT_19 / K_31 / COLD_6 and leave-top-k-out robustness.
"""
import os, re, time, math, zlib, bz2, lzma, pickle
import numpy as np
from scipy import stats

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
LATIN = ["F","U","TH","O","R","C","G","W","H","N","I","J","EO","P","X","S","T","B","E","M","L","NG","OE","D","A","AE","Y","IA","EA"]
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

def b29_m8(w):
    v = 0
    for r in w: v = (v * 29 + r) & 7
    return v

words, flat = [], []
for si, s in enumerate(lp2["sections"]):
    for li, raw_ln in enumerate(s["lines"]):
        ln = re.sub(r"\ufffd+", "•", raw_ln)
        for tok in re.split(r"[•]+", ln):
            w = [IX[ch] for ch in tok if ch in IX]
            if w:
                words.append((si, li, w))
                flat.extend(w)

arr = np.array(flat, dtype=np.int32)
N = len(arr)
d_pos = np.where(arr[1:] == arr[:-1])[0] + 1
gaps = np.diff(d_pos)

# Helper: generate pure 81% anti-doublet uniform stream of length N (exact LP2 doublet rate 0.6643%)
def gen_ad81(rng, n_len, p_dbl=86/12946):
    out = np.empty(n_len, dtype=np.int32)
    out[0] = int(rng.integers(0, 29))
    u = rng.random(n_len)
    r_step = rng.integers(1, 29, size=n_len)
    for i in range(1, n_len):
        if u[i] < p_dbl:
            out[i] = out[i - 1]
        else:
            out[i] = (out[i - 1] + int(r_step[i])) % 29
    return out

rng = np.random.default_rng(3301)

# ==============================================================================
# PART A: EXACT STATISTICAL TRUTH OF D_86 (min_gap=6, gap_ac1=+0.379, drift)
# ==============================================================================
print("="*98)
print("PART A: EXACT TRUTH OF D_86 (IS min_gap=6 REAL? IS gap_ac1=+0.379 REAL DRIFT OR OUTLIERS?)")
print("="*98)

r_pear, p_pear = stats.pearsonr(gaps[:-1], gaps[1:])
r_spear, p_spear = stats.spearmanr(gaps[:-1], gaps[1:])
# Check gap_ac1 after winsorizing / removing top 3 giant gaps (>500)
mask_no_giant = (gaps[:-1] < 500) & (gaps[1:] < 500)
r_ng, p_ng = stats.pearsonr(gaps[:-1][mask_no_giant], gaps[1:][mask_no_giant])
# Permutation p-value for Pearson & Spearman gap_ac1 (5,000 perms of gaps)
n_perm = 5000
perm_pear = np.empty(n_perm); perm_spear = np.empty(n_perm)
g_copy = gaps.copy()
for b in range(n_perm):
    rng.shuffle(g_copy)
    perm_pear[b]  = np.corrcoef(g_copy[:-1], g_copy[1:])[0, 1]
    perm_spear[b] = stats.spearmanr(g_copy[:-1], g_copy[1:]).statistic
p_perm_pear  = (np.sum(perm_pear >= r_pear) + 1) / (n_perm + 1)
p_perm_spear = (np.sum(perm_spear >= r_spear) + 1) / (n_perm + 1)

# KS test of 86 doublet positions vs Uniform(0, N)
ks_stat, ks_p = stats.kstest(d_pos / float(N), "uniform")

# Exact MC p-value for min_gap >= 6 under homogeneous AD-81% (5,000 sims of 86 random positions in 1..N-1)
mc_min_ge6 = 0
for _ in range(5000):
    pts = np.sort(rng.choice(N - 1, size=86, replace=False))
    if np.min(np.diff(pts)) >= 6:
        mc_min_ge6 += 1
p_mingap = (mc_min_ge6 + 1) / 5001.0

# Exact 2-regime changepoint scan on D_86 density (max likelihood ratio across all splits)
best_cp = (0.0, 0, 0, 0)
for split in range(500, N - 500, 50):
    c1 = int(np.sum(d_pos < split)); c2 = 86 - c1
    r1 = c1 / split; r2 = c2 / (N - split); r0 = 86 / N
    ll1 = (c1 * math.log(max(r1, 1e-12)) + (split - c1) * math.log(max(1 - r1, 1e-12)) +
           c2 * math.log(max(r2, 1e-12)) + (N - split - c2) * math.log(max(1 - r2, 1e-12)))
    ll0 = 86 * math.log(r0) + (N - 86) * math.log(1 - r0)
    lr = 2.0 * (ll1 - ll0)
    if lr > best_cp[0]: best_cp = (lr, split, c1, c2)
# Calibrate max LR against 1,000 uniform 86-point sims
mc_lr = []
for _ in range(1000):
    pts = np.sort(rng.choice(N - 1, size=86, replace=False))
    mlr = 0.0
    for split in range(500, N - 500, 200):
        c1 = int(np.sum(pts < split)); c2 = 86 - c1
        r1 = c1 / split; r2 = c2 / (N - split); r0 = 86 / N
        ll1 = (c1 * math.log(max(r1, 1e-12)) + (split - c1) * math.log(max(1 - r1, 1e-12)) +
               c2 * math.log(max(r2, 1e-12)) + (N - split - c2) * math.log(max(1 - r2, 1e-12)))
        ll0 = 86 * math.log(r0) + (N - 86) * math.log(1 - r0)
        if 2*(ll1 - ll0) > mlr: mlr = 2*(ll1 - ll0)
    mc_lr.append(mlr)
p_cp = (np.sum(np.array(mc_lr) >= best_cp[0]) + 1) / 1001.0

print(f"  gap_ac1 Pearson  = {r_pear:+.4f} (asymp p={p_pear:.5f}, perm p={p_perm_pear:.5f})")
print(f"  gap_ac1 Spearman = {r_spear:+.4f} (asymp p={p_spear:.5f}, perm p={p_perm_spear:.5f})  <-- RANK (outlier-proof!)")
print(f"  gap_ac1 excl >500= {r_ng:+.4f} (p={p_ng:.5f}, n={int(mask_no_giant.sum())} pairs)")
print(f"  min_gap >= 6 MC p= {p_mingap:.4f} (5,000 uniform 86-point sims -> NOT a hard cooldown!)")
print(f"  KS vs Uniform    = {ks_stat:.4f} (p={ks_p:.4f})")
print(f"  Max 2-regime CP  = LR={best_cp[0]:.2f} at rune {best_cp[1]} ({best_cp[2]}/{best_cp[1]}={best_cp[2]/best_cp[1]*100:.2f}% vs {best_cp[3]}/{N-best_cp[1]}={best_cp[3]/(N-best_cp[1])*100:.2f}%, MC p={p_cp:.4f})")
# Print adjacent giant gaps to see what drives gap_ac1!
big_idx = np.where(gaps >= 350)[0]
print(f"  Giant gaps (>=350) at gap indices {list(big_idx)}: {[(int(i), int(gaps[i]), int(gaps[i-1]) if i>0 else -1, int(gaps[i+1]) if i+1<len(gaps) else -1) for i in big_idx]}")

# ==============================================================================
# PART B: CRYPTOGRAPHIC INDISTINGUISHABILITY BATTERY vs 300 AD-81% UNIFORM STREAMS
# ==============================================================================
print("\n" + "="*98)
print("PART B: CRYPTOGRAPHIC INDISTINGUISHABILITY BATTERY (LP2 vs 300 PURE AD-81% RANDOM STREAMS)")
print("="*98)

N_MC = 300
null_streams = [gen_ad81(rng, N) for _ in range(N_MC)]

# B1: Continuous lag-k coincidence spectrum (k = 2..100)
def max_lag_z(seq, k_min=2, k_max=100):
    n = len(seq); best_z = 0.0; best_k = k_min; best_rate = 0.0
    for k in range(k_min, k_max + 1):
        m = n - k
        h = int(np.sum(seq[:-k] == seq[k:]))
        p0 = 1.0 / 29.0
        z = (h - m * p0) / math.sqrt(m * p0 * (1.0 - p0))
        if abs(z) > abs(best_z): best_z = z; best_k = k; best_rate = h / m * 100.0
    return best_z, best_k, best_rate

lp_lz, lp_lk, lp_lr = max_lag_z(arr, 2, 100)
mc_lzs = [abs(max_lag_z(ns, 2, 100)[0]) for ns in null_streams]
p_lag = (np.sum(np.array(mc_lzs) >= abs(lp_lz)) + 1) / (N_MC + 1)
print(f"  [B1 Lag k=2..100 Coincidence] LP2 max |z|={abs(lp_lz):.2f} (k={lp_lk}, rate={lp_lr:.3f}%, z={lp_lz:+.2f}) | AD-81% null med={np.median(mc_lzs):.2f} | MC p={p_lag:.4f}")

# B2: Lossless compression (zlib, bz2, lzma) on raw bytes (0..28)
lp_bytes = arr.astype(np.uint8).tobytes()
for cname, cfn in [("zlib-9", lambda b: len(zlib.compress(b, 9))),
                   ("bz2-9",  lambda b: len(bz2.compress(b, 9))),
                   ("lzma",   lambda b: len(lzma.compress(b)))]:
    lp_sz = cfn(lp_bytes)
    mc_sz = np.array([cfn(ns.astype(np.uint8).tobytes()) for ns in null_streams[:100]])
    z_c = (lp_sz - mc_sz.mean()) / (mc_sz.std() + 1e-9)
    p_c = (np.sum(mc_sz <= lp_sz) + 1) / 101.0
    print(f"  [B2 Compression {cname:6s}]    LP2={lp_sz:5d} B | AD-81% null={mc_sz.mean():.1f} +- {mc_sz.std():.1f} B | z={z_c:+.2f} | p(more compressible)={p_c:.4f}")

# B3: Full FFT power spectrum (6,473 frequencies) on raw C, C%2, C%4
def max_fft_norm(seq):
    x = seq.astype(np.float64) - np.mean(seq)
    pw = np.abs(np.fft.rfft(x)[1:]) ** 2
    norm = pw / (np.mean(pw) + 1e-12)
    idx = int(np.argmax(norm))
    return float(norm[idx]), idx + 1

for fname, fn in [("raw C", lambda s: s), ("C % 2", lambda s: s & 1), ("C % 4", lambda s: s & 3)]:
    lp_fp, lp_fi = max_fft_norm(fn(arr))
    mc_fp = np.array([max_fft_norm(fn(ns))[0] for ns in null_streams])
    p_fft = (np.sum(mc_fp >= lp_fp) + 1) / (N_MC + 1)
    print(f"  [B3 FFT 6473 freqs {fname:5s}] LP2 max_norm={lp_fp:.2f} (freq={lp_fi}, P={N/lp_fi:.1f}) | null med={np.median(mc_fp):.2f} | MC p={p_fft:.4f}")

# B4: Nonlinear Mutual Information I(C[t]; C[t-k]) for k = 1..15 (bits)
def calc_mi(seq, k):
    a = seq[:-k]; b = seq[k:]; m = len(a)
    joint = np.bincount(a * 29 + b, minlength=841).reshape(29, 29).astype(np.float64)
    px = joint.sum(axis=1) / m; py = joint.sum(axis=0) / m
    pxy = joint / m
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / (px[:, None] * py[None, :])[mask])))

print("  [B4 Nonlinear Mutual Information I(C[t]; C[t-k]) k=1..10 vs AD-81% null (100 sims)]:")
for k in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
    lp_mi = calc_mi(arr, k)
    mc_mi = np.array([calc_mi(ns, k) for ns in null_streams[:100]])
    z_mi = (lp_mi - mc_mi.mean()) / (mc_mi.std() + 1e-9)
    p_mi = (np.sum(mc_mi >= lp_mi) + 1) / 101.0
    flag = " <---" if p_mi < 0.05 else ""
    print(f"    lag k={k:2d}: LP2 MI={lp_mi:.5f} bits | AD-81% null={mc_mi.mean():.5f} +- {mc_mi.std():.5f} | z={z_mi:+.2f} | p={p_mi:.4f}{flag}")

# B5: Cross-word nonlinear MI between word-end w_{i-1}[-1] and next word-start w_i[0], and w_{i-1}[0] vs w_i[0]
w_ends = np.array([w[-1] for _, _, w in words[:-1]], dtype=np.int32)
w_stts = np.array([w[0]  for _, _, w in words[1:]],  dtype=np.int32)
w_st0  = np.array([w[0]  for _, _, w in words[:-1]], dtype=np.int32)
def pair_mi(a, b):
    m = len(a)
    joint = np.bincount(a * 29 + b, minlength=841).reshape(29, 29).astype(np.float64)
    px = joint.sum(axis=1) / m; py = joint.sum(axis=0) / m; pxy = joint / m
    mask = pxy > 0
    return float(np.sum(pxy[mask] * np.log2(pxy[mask] / (px[:, None] * py[None, :])[mask])))

mi_e2s = pair_mi(w_ends, w_stts)
mi_s2s = pair_mi(w_st0, w_stts)
# Compare with 100 AD-81% streams sliced at exact LP2 word boundaries
w_starts_idx = np.zeros(len(words), dtype=np.int32); w_ends_idx = np.zeros(len(words), dtype=np.int32)
pos = 0
for i, (_, _, w) in enumerate(words):
    w_starts_idx[i] = pos; w_ends_idx[i] = pos + len(w) - 1; pos += len(w)
mc_e2s = np.array([pair_mi(ns[w_ends_idx[:-1]], ns[w_starts_idx[1:]]) for ns in null_streams[:100]])
mc_s2s = np.array([pair_mi(ns[w_starts_idx[:-1]], ns[w_starts_idx[1:]]) for ns in null_streams[:100]])
print(f"  [B5 Cross-Word MI] end->start: LP2={mi_e2s:.5f} vs null={mc_e2s.mean():.5f} (p={(np.sum(mc_e2s>=mi_e2s)+1)/101:.4f}) | "
      f"start->start: LP2={mi_s2s:.5f} vs null={mc_s2s.mean():.5f} (p={(np.sum(mc_s2s>=mi_s2s)+1)/101:.4f})")

# ==============================================================================
# PART C: EXACT WORD-LEVEL ANATOMY OF UHOT_19 & LEAVE-TOP-K-OUT ROBUSTNESS
# ==============================================================================
print("\n" + "="*98)
print("PART C: EXACT ANATOMY OF ALL UHOT HIT WORDS & LEAVE-TOP-K-OUT ROBUSTNESS")
print("="*98)

L6 = [(si, li, w) for si, li, w in words if len(w) >= 6]
u_hits = []
for si, li, w in L6:
    L = len(w); n8 = b29_m8(w); l2 = w[-1] & 1
    if n8 == 4 and l2 == 1:
        hs = [p for p in range(L - 5) if w[p] == w[p + 5]]
        if hs:
            u_hits.append((len(hs), si, li, L, w, hs))

u_hits.sort(reverse=True)
print(f"  All {len(u_hits)} UHOT hit words ({sum(x[0] for x in u_hits)} hits out of 101 pairs, 40 UHOT words total):")
for nh, si, li, L, w, hs in u_hits:
    tx = "-".join(LATIN[r] for r in w)
    h_runes = [LATIN[w[p]] for p in hs]
    print(f"    Sec{si:2d} L{li:2d} len={L:2d} hits={nh} pos={hs} ({h_runes}) w[-1]={LATIN[w[-1]]}({w[-1]:2d},m8={w[-1]&7}) | {tx}")

# Leave-top-k-out robustness on K (31/246) and UHOT (19/101)
k_words = [(sum(1 for p in range(len(w)-5) if w[p]==w[p+5]), len(w)-5, b29_m8(w)==4)
           for _, _, w in L6 if (sum(w)&3)==0 and (w[-1]&1)==1]
k_words.sort(reverse=True)
print("\n  Leave-top-k multi-hit words out robustness (vs 3.45% uniform):")
for drop_k in [0, 1, 2, 3, 5]:
    rem_k = k_words[drop_k:]
    hk = sum(x[0] for x in rem_k); pk = sum(x[1] for x in rem_k)
    rem_u = [x for x in rem_k if x[2]]
    hu = sum(x[0] for x in rem_u); pu = sum(x[1] for x in rem_u)
    pk_val = stats.binomtest(hk, pk, 1/29, alternative="greater").pvalue
    pu_val = stats.binomtest(hu, pu, 1/29, alternative="greater").pvalue
    print(f"    Drop top-{drop_k} hit words: K={hk:2d}/{pk:3d} ({hk/pk*100:5.2f}%, p={pk_val:.2e}) | UHOT={hu:2d}/{pu:3d} ({hu/pu*100:5.2f}%, p={pu_val:.2e})")

print(f"\n[DONE] Wave 33 completed in {time.time() - t0:.2f}s.")
