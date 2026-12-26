"""
Wave 29A: Deep Forensics on Spatial & Causal Coupling Between LP2's Two Main Fingerprints:
  (1) Global ~81% Anti-Doublet (86/12,946 = 0.664%, min_gap=6, gap_ac1=+0.379)
  (2) Whole-Word Lag-5 Arithmetic Law (104/2,106 = 4.94%, K=12.60%, UHOT=18.81%, COLD=1.15%)

Tests:
  29A-1: Section-level (14) & non-overlapping 500-rune block (26) spatial correlations
  29A-2: Local doublet proximity (d_prev_dbl, d_next_dbl, inside-word doublet) vs ww_lag5
  29A-3: Doublet-regime stratification (Active-Bypass bursts vs Medium vs Doublet Deserts)
  29A-4: Neighbor-word & positional context triggers around HIT_93 / K / UHOT / COLD words
  29A-5: Do the 86 doublets themselves obey any (S%2, S%4, N%8, l2, K, UHOT, COLD) word-class law?
"""
import os, re, time, math, pickle
import numpy as np
from scipy import stats

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

def b29_m8(w):
    v = 0
    for r in w:
        v = (v * 29 + r) & 7
    return v

# Parse exact clean corpus with global rune offsets, section/line/word indices
words = []       # list of dicts
flat_runes = []
rune_to_wi = []
gi = 0
for si, s in enumerate(lp2["sections"]):
    sec_pos = 0
    for li, raw_ln in enumerate(s["lines"]):
        ln = re.sub(r"\ufffd+", "•", raw_ln)
        toks = [t for t in re.split(r"[•]+", ln) if any(ch in IX for ch in t)]
        for w_in_ln, tok in enumerate(toks):
            w = [IX[ch] for ch in tok if ch in IX]
            if not w: continue
            L = len(w)
            s4 = sum(w) & 3; s2 = s4 & 1; l2 = w[-1] & 1; n8 = b29_m8(w)
            hits = [p for p in range(L - 5) if w[p] == w[p + 5]] if L >= 6 else []
            n_pairs = max(0, L - 5)
            wi = len(words)
            words.append({
                "wi": wi, "si": si, "li": li, "w_in_ln": w_in_ln, "ln_len": len(toks),
                "w": w, "L": L, "g_start": gi, "g_end": gi + L - 1, "sec_start": sec_pos,
                "s2": s2, "s4": s4, "l2": l2, "n8": n8,
                "is_k": (s4 == 0 and l2 == 1),
                "is_u": (n8 == 4 and l2 == 1),
                "is_c": (s2 == 1 and l2 == 0),
                "n_pairs": n_pairs, "n_hits": len(hits), "hits": hits,
            })
            for r in w:
                flat_runes.append(r); rune_to_wi.append(wi)
            gi += L; sec_pos += L

arr = np.array(flat_runes, dtype=np.int32)
N = len(arr)
d_pos = np.where(arr[1:] == arr[:-1])[0] + 1   # 86 exact doublet positions (index of 2nd rune)
d_set = set(int(p) for p in d_pos)
print(f"Loaded LP2: N={N:,} runes, {len(words):,} words, {len(d_pos)} doublets, "
      f"{sum(w['n_hits'] for w in words)}/{sum(w['n_pairs'] for w in words)} ww_lag5 hits.")

# Precompute for each global position i: distance to previous doublet, distance to next doublet, local gap size
prev_dbl_dist = np.full(N, 99999, dtype=np.int32)
next_dbl_dist = np.full(N, 99999, dtype=np.int32)
local_gap     = np.full(N, 99999, dtype=np.int32)

last = -99999
for i in range(N):
    if i in d_set:
        last = i
    if last >= 0:
        prev_dbl_dist[i] = i - last

nxt = 999999
for i in range(N - 1, -1, -1):
    if i in d_set:
        nxt = i
    if nxt < 999999:
        next_dbl_dist[i] = nxt - i

# Assign each rune to the doublet-to-doublet interval it falls inside
for k in range(len(d_pos) - 1):
    a, b = int(d_pos[k]), int(d_pos[k + 1])
    local_gap[a:b] = b - a
local_gap[:int(d_pos[0])] = int(d_pos[0])
local_gap[int(d_pos[-1]):] = N - int(d_pos[-1])

# ==============================================================================
# TEST 29A-1: SECTION-LEVEL (14) & 500-RUNE BLOCK (26) SPATIAL CORRELATIONS
# ==============================================================================
print("\n" + "="*96)
print("TEST 29A-1: SPATIAL CORRELATION (DOUBLETS vs ww_lag5 / K / UHOT / COLD)")
print("="*96)

sec_dbl, sec_ww5, sec_k, sec_u, sec_c = [], [], [], [], []
print(f"  {'Sec':>3s} | {'Runes':>5s} {'Dbl':>3s} {'Dbl%':>6s} | {'ww5':>7s} {'ww5%':>6s} | {'K':>5s} {'K%':>6s} | {'UHOT':>5s} {'U%':>6s} | {'COLD':>5s} {'C%':>6s}")
print("  " + "-"*84)
for si in range(14):
    sw = [w for w in words if w["si"] == si]
    g0, g1 = sw[0]["g_start"], sw[-1]["g_end"]
    n_r = g1 - g0 + 1
    n_d = int(np.sum((d_pos > g0) & (d_pos <= g1)))
    dp  = n_d / max(n_r - 1, 1) * 100.0
    tp = sum(w["n_pairs"] for w in sw); th = sum(w["n_hits"] for w in sw)
    kp = sum(w["n_pairs"] for w in sw if w["is_k"]); kh = sum(w["n_hits"] for w in sw if w["is_k"])
    up = sum(w["n_pairs"] for w in sw if w["is_u"]); uh = sum(w["n_hits"] for w in sw if w["is_u"])
    cp = sum(w["n_pairs"] for w in sw if w["is_c"]); ch = sum(w["n_hits"] for w in sw if w["is_c"])
    sec_dbl.append(dp); sec_ww5.append(th / max(tp, 1) * 100.0)
    sec_k.append(kh / kp * 100.0 if kp > 0 else np.nan)
    sec_u.append(uh / up * 100.0 if up > 0 else np.nan)
    sec_c.append(ch / cp * 100.0 if cp > 0 else np.nan)
    ks = f"{kh/kp*100:5.1f}%" if kp > 0 else "   -- "
    us = f"{uh/up*100:5.1f}%" if up > 0 else "   -- "
    cs = f"{ch/cp*100:5.1f}%" if cp > 0 else "   -- "
    print(f"  {si:3d} | {n_r:5d} {n_d:3d} {dp:5.2f}% | {th:2d}/{tp:4d} {th/max(tp,1)*100:5.2f}% | {kh:2d}/{kp:2d} {ks} | {uh:2d}/{up:2d} {us} | {ch:2d}/{cp:2d} {cs}")

for label, vec in [("ww5%", sec_ww5), ("K%", sec_k), ("UHOT%", sec_u), ("COLD%", sec_c)]:
    mask = ~np.isnan(vec)
    rho, p_rho = stats.spearmanr(np.array(sec_dbl)[mask], np.array(vec)[mask])
    r, p_r     = stats.pearsonr(np.array(sec_dbl)[mask], np.array(vec)[mask])
    print(f"  Section-level (n={int(mask.sum()):2d}) dbl% vs {label:5s}: Spearman rho={rho:+.3f} (p={p_rho:.4f}) | Pearson r={r:+.3f} (p={p_r:.4f})")

# Non-overlapping 500-rune blocks (26 blocks -> ~500 runes each, clean independent spatial test)
blk_size = 500
n_blk = N // blk_size
b_dbl, b_ww5, b_k, b_u, b_c = [], [], [], [], []
for bi in range(n_blk):
    a, b = bi * blk_size, (bi + 1) * blk_size
    nd = int(np.sum((d_pos >= a) & (d_pos < b)))
    bw = [w for w in words if a <= w["g_start"] < b and w["L"] >= 6]
    tp = sum(w["n_pairs"] for w in bw); th = sum(w["n_hits"] for w in bw)
    kp = sum(w["n_pairs"] for w in bw if w["is_k"]); kh = sum(w["n_hits"] for w in bw if w["is_k"])
    up = sum(w["n_pairs"] for w in bw if w["is_u"]); uh = sum(w["n_hits"] for w in bw if w["is_u"])
    cp = sum(w["n_pairs"] for w in bw if w["is_c"]); ch = sum(w["n_hits"] for w in bw if w["is_c"])
    b_dbl.append(nd / blk_size * 100.0)
    b_ww5.append(th / max(tp, 1) * 100.0)
    b_k.append(kh / kp * 100.0 if kp >= 3 else np.nan)
    b_u.append(uh / up * 100.0 if up >= 2 else np.nan)
    b_c.append(ch / cp * 100.0 if cp >= 5 else np.nan)

print(f"\n  500-rune non-overlapping blocks (n={n_blk}):")
for label, vec in [("ww5%", b_ww5), ("K%", b_k), ("UHOT%", b_u), ("COLD%", b_c)]:
    mask = ~np.isnan(vec)
    rho, p_rho = stats.spearmanr(np.array(b_dbl)[mask], np.array(vec)[mask])
    r, p_r     = stats.pearsonr(np.array(b_dbl)[mask], np.array(vec)[mask])
    print(f"    Block-500 (n={int(mask.sum()):2d}) dbl% vs {label:5s}: Spearman rho={rho:+.3f} (p={p_rho:.4f}) | Pearson r={r:+.3f} (p={p_r:.4f})")

# ==============================================================================
# TEST 29A-2: LOCAL DOUBLET PROXIMITY & COOLDOWN COUPLING
# ==============================================================================
print("\n" + "="*96)
print("TEST 29A-2: LOCAL DOUBLET PROXIMITY (d_prev_dbl, d_next_dbl, doublet-in-word) vs ww_lag5")
print("="*96)

L6 = [w for w in words if w["L"] >= 6]
# Pair-level proximity: for each lag-5 pair (p, p+5), distance from p+5 to previous doublet
for sub_name, sub_ws in [("ALL L>=6", L6),
                         ("K (S%4==0,l2=1)", [w for w in L6 if w["is_k"]]),
                         ("UHOT (N8=4,l2=1)", [w for w in L6 if w["is_u"]]),
                         ("COLD (S2=1,l2=0)", [w for w in L6 if w["is_c"]])]:
    d_hit, d_no = [], []
    n_hit, n_no = [], []
    for w in sub_ws:
        for p in range(w["L"] - 5):
            g_pos = w["g_start"] + p + 5
            dp = int(prev_dbl_dist[g_pos])
            dn = int(next_dbl_dist[g_pos])
            if w["w"][p] == w["w"][p + 5]:
                if dp < 50000: d_hit.append(dp)
                if dn < 50000: n_hit.append(dn)
            else:
                if dp < 50000: d_no.append(dp)
                if dn < 50000: n_no.append(dn)
    u_prev = stats.mannwhitneyu(d_hit, d_no, alternative="two-sided").pvalue if len(d_hit) >= 3 else 1.0
    u_next = stats.mannwhitneyu(n_hit, n_no, alternative="two-sided").pvalue if len(n_hit) >= 3 else 1.0
    print(f"  [{sub_name:17s}] d_prev_dbl: hit med={np.median(d_hit):5.1f} vs no={np.median(d_no):5.1f} (MW p={u_prev:.4f}) | "
          f"d_next_dbl: hit med={np.median(n_hit):5.1f} vs no={np.median(n_no):5.1f} (MW p={u_next:.4f})")

print("\n  Recent-doublet window test on ALL 2,106 lag-5 pairs (d_prev_dbl <= W vs > W):")
for W in [10, 20, 30, 50, 100]:
    h_in = t_in = h_out = t_out = 0
    for w in L6:
        for p in range(w["L"] - 5):
            g_pos = w["g_start"] + p + 5
            is_h = int(w["w"][p] == w["w"][p + 5])
            if prev_dbl_dist[g_pos] <= W:
                t_in += 1; h_in += is_h
            else:
                t_out += 1; h_out += is_h
    _, fp = stats.fisher_exact([[h_in, t_in - h_in], [h_out, t_out - h_out]])
    print(f"    d_prev <= {W:3d}: {h_in:2d}/{t_in:4d} ({h_in/max(t_in,1)*100:5.2f}%) vs >{W:3d}: {h_out:3d}/{t_out:4d} ({h_out/max(t_out,1)*100:5.2f}%) | Fisher p={fp:.4f}")

# Words that contain an internal doublet vs no internal doublet
h_dw = t_dw = h_ndw = t_ndw = 0
for w in L6:
    has_d = any(w["w"][j] == w["w"][j - 1] for j in range(1, w["L"]))
    if has_d: t_dw += w["n_pairs"]; h_dw += w["n_hits"]
    else:     t_ndw += w["n_pairs"]; h_ndw += w["n_hits"]
_, fp_dw = stats.fisher_exact([[h_dw, t_dw - h_dw], [h_ndw, t_ndw - h_ndw]])
print(f"  Word contains internal doublet: {h_dw}/{t_dw} ({h_dw/max(t_dw,1)*100:.2f}%) vs no doublet: {h_ndw}/{t_ndw} ({h_ndw/max(t_ndw,1)*100:.2f}%) | Fisher p={fp_dw:.4f}")

# Reverse direction: after a ww_lag5 hit, does a doublet occur more/less often in next 1..30 runes?
hit_gpos = [w["g_start"] + p + 5 for w in L6 for p in w["hits"]]
no_gpos  = [w["g_start"] + p + 5 for w in L6 for p in range(w["L"] - 5) if p not in w["hits"]]
for W in [10, 20, 30, 50]:
    dh = sum(1 for g in hit_gpos if 0 < next_dbl_dist[g] <= W)
    dn = sum(1 for g in no_gpos  if 0 < next_dbl_dist[g] <= W)
    _, fp = stats.fisher_exact([[dh, len(hit_gpos) - dh], [dn, len(no_gpos) - dn]])
    print(f"  Reverse (dbl within next {W:2d}r after lag-5): HIT {dh:2d}/{len(hit_gpos)} ({dh/len(hit_gpos)*100:5.2f}%) vs NOHIT {dn:3d}/{len(no_gpos)} ({dn/len(no_gpos)*100:5.2f}%) | p={fp:.4f}")

# ==============================================================================
# TEST 29A-3: DOUBLET-REGIME STRATIFICATION (BURSTS vs MEDIUM vs DESERTS)
# ==============================================================================
print("\n" + "="*96)
print("TEST 29A-3: DOUBLET REGIME STRATIFICATION (ACTIVE BYPASS BURSTS vs MEDIUM vs DOUBLET DESERTS)")
print("="*96)

regimes = [
    ("HIGH-DBL BURST (gap <= 80)",   lambda g: g <= 80),
    ("MEDIUM-DBL     (81..200)",     lambda g: 81 <= g <= 200),
    ("LOW-DBL DESERT (gap > 200)",   lambda g: g > 200),
]
print(f"  {'Regime':28s} | {'Runes':>5s} | {'ww5':>9s} {'ww5%':>6s} | {'K':>7s} {'K%':>6s} | {'UHOT':>6s} {'U%':>6s} | {'COLD':>7s} {'C%':>6s}")
print("  " + "-"*90)
reg_tables = {"ww5": [], "K": [], "UHOT": [], "COLD": []}
for rname, cond in regimes:
    n_r = int(np.sum([cond(int(local_gap[i])) for i in range(N)]))
    rw = [w for w in L6 if cond(int(local_gap[w["g_start"] + w["L"] // 2]))]
    tp = sum(w["n_pairs"] for w in rw); th = sum(w["n_hits"] for w in rw)
    kp = sum(w["n_pairs"] for w in rw if w["is_k"]); kh = sum(w["n_hits"] for w in rw if w["is_k"])
    up = sum(w["n_pairs"] for w in rw if w["is_u"]); uh = sum(w["n_hits"] for w in rw if w["is_u"])
    cp = sum(w["n_pairs"] for w in rw if w["is_c"]); ch = sum(w["n_hits"] for w in rw if w["is_c"])
    reg_tables["ww5"].append([th, tp - th])
    reg_tables["K"].append([kh, kp - kh])
    reg_tables["UHOT"].append([uh, up - uh])
    reg_tables["COLD"].append([ch, cp - ch])
    print(f"  {rname:28s} | {n_r:5d} | {th:3d}/{tp:5d} {th/max(tp,1)*100:5.2f}% | {kh:2d}/{kp:4d} {kh/max(kp,1)*100:5.2f}% | "
          f"{uh:2d}/{up:3d} {uh/max(up,1)*100:5.2f}% | {ch:2d}/{cp:4d} {ch/max(cp,1)*100:5.2f}%")

for key in ["ww5", "K", "UHOT", "COLD"]:
    tbl = np.array(reg_tables[key])
    chi2, p_chi, _, _ = stats.chi2_contingency(tbl) if np.all(tbl.sum(axis=1) > 0) and tbl[:, 0].sum() > 0 else (0.0, 1.0, 0, None)
    print(f"  3-Regime homogeneity chi2 for {key:4s}: chi2={chi2:.3f}, p={p_chi:.4f}")

# ==============================================================================
# TEST 29A-4: NEIGHBOR-WORD & POSITIONAL CONTEXT TRIGGERS AROUND HIT_93 / K / UHOT
# ==============================================================================
print("\n" + "="*96)
print("TEST 29A-4: NEIGHBOR-WORD & POSITIONAL CONTEXT TRIGGERS (ALL L>=6 AND INSIDE K)")
print("="*96)

# Build context features for each L>=6 word
ctx_tests = [
    ("prev_w len >= 5",         lambda w: w["wi"] > 0 and words[w["wi"]-1]["L"] >= 5),
    ("next_w len >= 5",         lambda w: w["wi"] < len(words)-1 and words[w["wi"]+1]["L"] >= 5),
    ("prev_w sum%2 == 0",       lambda w: w["wi"] > 0 and words[w["wi"]-1]["s2"] == 0),
    ("next_w sum%2 == 0",       lambda w: w["wi"] < len(words)-1 and words[w["wi"]+1]["s2"] == 0),
    ("prev_w l2 == 1",          lambda w: w["wi"] > 0 and words[w["wi"]-1]["l2"] == 1),
    ("next_w l2 == 1",          lambda w: w["wi"] < len(words)-1 and words[w["wi"]+1]["l2"] == 1),
    ("prev_w is_k",             lambda w: w["wi"] > 0 and words[w["wi"]-1]["is_k"]),
    ("next_w is_k",             lambda w: w["wi"] < len(words)-1 and words[w["wi"]+1]["is_k"]),
    ("prev_w had lag5 hit",     lambda w: w["wi"] > 0 and words[w["wi"]-1]["n_hits"] > 0),
    ("next_w had lag5 hit",     lambda w: w["wi"] < len(words)-1 and words[w["wi"]+1]["n_hits"] > 0),
    ("sent_first_word",         lambda w: w["w_in_ln"] == 0),
    ("sent_last_word",          lambda w: w["w_in_ln"] == w["ln_len"] - 1),
    ("w_in_ln % 2 == 0",        lambda w: (w["w_in_ln"] & 1) == 0),
    ("global_wi % 2 == 0",      lambda w: (w["wi"] & 1) == 0),
    ("g_start % 2 == 0",        lambda w: (w["g_start"] & 1) == 0),
    ("g_start % 5 == 0",        lambda w: (w["g_start"] % 5) == 0),
    ("sec_start % 5 == 0",      lambda w: (w["sec_start"] % 5) == 0),
    ("prev_end == cur_start%2", lambda w: w["wi"] > 0 and (words[w["wi"]-1]["w"][-1] & 1) == (w["w"][0] & 1)),
]

for scope_name, scope_ws in [("ALL L>=6 (2,106 pairs)", L6), ("INSIDE K (246 pairs)", [w for w in L6 if w["is_k"]])]:
    print(f"\n  --- Context scan: {scope_name} (18 features, Bonf threshold p < {0.05/18:.4f}) ---")
    rows = []
    for fname, fcond in ctx_tests:
        h1 = t1 = h0 = t0 = 0
        for w in scope_ws:
            if fcond(w): t1 += w["n_pairs"]; h1 += w["n_hits"]
            else:        t0 += w["n_pairs"]; h0 += w["n_hits"]
        _, fp = stats.fisher_exact([[h1, t1 - h1], [h0, t0 - h0]]) if (t1 > 0 and t0 > 0) else (1.0, 1.0)
        rows.append((fp, fname, h1, t1, h0, t0))
    rows.sort()
    for fp, fname, h1, t1, h0, t0 in rows[:6]:
        bp = min(1.0, fp * len(ctx_tests))
        print(f"    {fname:24s}: TRUE={h1:2d}/{t1:4d} ({h1/max(t1,1)*100:5.2f}%) vs FALSE={h0:3d}/{t0:4d} ({h0/max(t0,1)*100:5.2f}%) | p={fp:.4f} (Bonf={bp:.4f})")

# ==============================================================================
# TEST 29A-5: DO THE 86 DOUBLETS THEMSELVES OBEY ANY WORD-CLASS LAW (K / UHOT / COLD)?
# ==============================================================================
print("\n" + "="*96)
print("TEST 29A-5: DO THE 86 DOUBLETS OBEY ANY (S%2, S%4, N%8, l2, K, UHOT, COLD) WORD-CLASS LAW?")
print("="*96)

# Count within-word adjacent pairs (L-1 per word) & within-word doublets across word classes (ALL 2,893 words!)
preds = [
    ("sum%2 == 0",       lambda w: w["s2"] == 0),
    ("sum%4 == 0",       lambda w: w["s4"] == 0),
    ("w[-1]%2 == 1",     lambda w: w["l2"] == 1),
    ("N%8 == 4",         lambda w: w["n8"] == 4),
    ("K (S%4==0&l2=1)",  lambda w: w["is_k"]),
    ("UHOT (N8=4&l2=1)", lambda w: w["is_u"]),
    ("COLD (S2=1&l2=0)", lambda w: w["is_c"]),
    ("w[-1]%8 == 5",     lambda w: (w["w"][-1] & 7) == 5),
]
print("  Within-word doublets (63/10,054 = 0.627% across all 2,893 words):")
for pname, pfn in preds:
    d1 = n1 = d0 = n0 = 0
    for w in words:
        if w["L"] < 2: continue
        nd = sum(1 for j in range(1, w["L"]) if w["w"][j] == w["w"][j - 1])
        np_w = w["L"] - 1
        if pfn(w): d1 += nd; n1 += np_w
        else:      d0 += nd; n0 += np_w
    _, fp = stats.fisher_exact([[d1, n1 - d1], [d0, n0 - d0]])
    print(f"    {pname:18s}: TRUE={d1:2d}/{n1:4d} ({d1/max(n1,1)*100:5.3f}%) vs FALSE={d0:2d}/{n0:4d} ({d0/max(n0,1)*100:5.3f}%) | Fisher p={fp:.4f}")

# Cross-word doublets (23/2,892 = 0.795%) by preceding word or current word class!
print("\n  Cross-word doublets (23/2,892 = 0.795%) by current word class:")
for pname, pfn in [("K", lambda w: w["is_k"]), ("UHOT", lambda w: w["is_u"]), ("COLD", lambda w: w["is_c"]), ("w[-1]%2==1", lambda w: w["l2"] == 1)]:
    d1 = n1 = d0 = n0 = 0
    for i in range(1, len(words)):
        is_xd = int(words[i]["w"][0] == words[i - 1]["w"][-1])
        if pfn(words[i]): d1 += is_xd; n1 += 1
        else:             d0 += is_xd; n0 += 1
    _, fp = stats.fisher_exact([[d1, n1 - d1], [d0, n0 - d0]])
    print(f"    cur {pname:10s}: TRUE={d1:2d}/{n1:4d} ({d1/max(n1,1)*100:5.3f}%) vs FALSE={d0:2d}/{n0:4d} ({d0/max(n0,1)*100:5.3f}%) | Fisher p={fp:.4f}")

print(f"\n[DONE] Wave 29A completed in {time.time() - t0:.2f}s.")
