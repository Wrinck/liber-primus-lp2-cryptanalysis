r"""
Wave 39 — Pre-Registered Round-4 Discriminating Suite (Claude Opus 5.6 + GPT-6.3 Astra)
  Seed: 3901 (conservative p_MC = (1+k)/(1+N); mandatory positive controls on EVERY test!)

  Clean Errata LP2: 2,893 words, 12,947 runes, 173 lines, 14 sections, 2,106 lag-5 pairs, 104 hits.

  W39-A (Opus 5.6 Test A + GPT-6.3 Test B):
    1. Opus 5.6 Pre-Registered Predicate H(w) = [S%4==0, w[-1]%8==5] vs S%4==0 & other odd w[-1]:
       - Separate counters for C(5), P(13), NG(21), and S(15) (pre-declared cell!), on INT (1,290) & ALL (2,106) & H1/H2.
       - Null: 10,000 full S_29 relabelings (0..28) recomputing ALL 16 (S%4==a, last%8==b odd) predicates -> max-score!
       - Positive Control CTRL-A: synthetic AD-81% corpus with lag-5 injection strictly under H_GP(w).
    2. GPT-6.3 CV Log-Loss Transportability across Relabeling Ladder:
       - Fit compact whole-word numeric ridge logistic model under GP 0..28 vs:
           full (S_29, N=2,000), parity (x mod 2, N=2,000), mod4 (x mod 4, N=2,000), mod8 (sanity N=200)
       - Metric: 14-fold grouped-section CV log-loss gain over (L + intercept) baseline.
       - Positive Controls: CTRL-B1 (true arithmetic injection) & CTRL-B2 (pure positional repair).

  W39-B (Opus 5.6 Test B + GPT-6.3 Test A):
    - Compare nested models predicting Y_{w,p} = 1[w[p] == w[p+5]] on ALL (2,106) & INT (1,290) & STRICT INT (731):
        M_base      : [1, L]
        M_alg_no_m8 : [1, L, S%2, l2, S%4==0, HOT, COLD, K]               (strictly pre-W20A, no m8==5)
        M_alg       : M_alg_no_m8 + [last%8==5]                            (whole-word numeric ONLY)
        M_pos_only  : [1, L, p, d_end, is_bnd, w[p]%2, w[p+5]%2, sec_norm] (positional/pair-marginal ONLY)
        M_pos_clean : M_alg + [p, d_end, is_bnd]                           (M_alg + pure position)
        M_pos_full  : M_alg + [p, d_end, is_bnd, w[p]%2, w[p+5]%2, sec_norm]
        M_filt_int  : M_alg + [L*p, is_bnd*S%2, is_bnd*l2]                 (check interaction filtering)
    - Metrics:
        * 14-fold grouped-section CV log-loss difference dLL = CV(M_alg) - CV(M_pos)
        * Word-cluster bootstrap (B=2,000 resamples) 95% CI on dLL
        * Held-out H1 (Sec 0..6) vs H2 (Sec 7..13) sign consistency
        * Calibration of UHOT / K / COLD hit rates (observed vs held-out predicted)
        * Mode-C conditional permutation null (N=2,000 perms/word) for positional gain
    - Mandatory Positive Controls:
        * CTRL-ALG : pure whole-word arithmetic lag-5 injection (no positional bias)
        * CTRL-POS : pure positional lag-5 repair (targets p==1 / boundary)
"""
import os, re, time, math, pickle
import numpy as np
from numba import njit

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

words = []
for si, s in enumerate(lp2["sections"]):
    for li, raw_ln in enumerate(s["lines"]):
        ln = re.sub(r"\ufffd+", "•", raw_ln)
        for tok in re.split(r"[•]+", ln):
            w = [IX[ch] for ch in tok if ch in IX]
            if w:
                words.append({"wi": len(words), "si": si, "li": li, "w": np.array(w, dtype=np.int32), "L": len(w)})

assert len(words) == 2893
n_pairs_all = sum(max(0, d["L"] - 5) for d in words)
n_hits_all = sum(1 for d in words for p in range(d["L"] - 5) if d["w"][p] == d["w"][p + 5])
assert n_pairs_all == 2106 and n_hits_all == 104
print(f"Loaded errata-clean LP2: {len(words)} words, {n_hits_all}/{n_pairs_all} lag-5 hits.")

# Pre-pack L>=6 words for fast Numba relabeling
w6 = [d for d in words if d["L"] >= 6]
nw6 = len(w6)
maxL = max(d["L"] for d in w6)
W_MAT = np.full((nw6, maxL), -1, dtype=np.int32)
W_LEN = np.zeros(nw6, dtype=np.int32)
W_SEC = np.zeros(nw6, dtype=np.int32)
W_HITS_ALL = np.zeros(nw6, dtype=np.int32)
W_PAIRS_ALL = np.zeros(nw6, dtype=np.int32)
W_HITS_INT = np.zeros(nw6, dtype=np.int32)
W_PAIRS_INT = np.zeros(nw6, dtype=np.int32)
W_HITS_SINT = np.zeros(nw6, dtype=np.int32)
W_PAIRS_SINT = np.zeros(nw6, dtype=np.int32)

for i, d in enumerate(w6):
    L = d["L"]; w = d["w"]
    W_MAT[i, :L] = w; W_LEN[i] = L; W_SEC[i] = d["si"]
    W_PAIRS_ALL[i] = L - 5
    W_HITS_ALL[i] = sum(1 for p in range(L - 5) if w[p] == w[p + 5])
    if L >= 7:
        W_PAIRS_INT[i] = L - 6  # p+5 < L-1 -> p in 0..L-7
        W_HITS_INT[i] = sum(1 for p in range(L - 6) if w[p] == w[p + 5])
    if L >= 8:
        W_PAIRS_SINT[i] = L - 7  # 1 <= p <= L-7
        W_HITS_SINT[i] = sum(1 for p in range(1, L - 6) if w[p] == w[p + 5])

# Exact 29-count matrix for instant S_pi(w) = sum_r cnt[w, r] * pi[r]
W_CNT = np.zeros((nw6, 29), dtype=np.int32)
W_LAST = np.zeros(nw6, dtype=np.int32)
for i, d in enumerate(w6):
    for r in d["w"]:
        W_CNT[i, r] += 1
    W_LAST[i] = d["w"][-1]

# ==============================================================================
# FAST RIDGE LOGISTIC REGRESSION (Exact Newton-Raphson, NumPy)
# ==============================================================================
def fit_ridge_logit(X, y, l2=1.0, max_iter=20):
    n, d = X.shape
    beta = np.zeros(d, dtype=np.float64)
    # Initialize intercept
    ym = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    beta[0] = math.log(ym / (1.0 - ym))
    reg = np.eye(d, dtype=np.float64) * l2
    reg[0, 0] = 0.0
    for _ in range(max_iter):
        z = np.clip(X @ beta, -25.0, 25.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = X.T @ (p - y) + reg @ beta
        w = p * (1.0 - p) + 1e-9
        H = (X.T * w) @ X + reg
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta

def pred_prob(X, beta):
    z = np.clip(X @ beta, -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-z))

def mean_logloss(y, p):
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

def section_cv_preds(X, y, secs, l2=1.0):
    oof = np.zeros(len(y), dtype=np.float64)
    for si in np.unique(secs):
        tr = (secs != si); va = (secs == si)
        b = fit_ridge_logit(X[tr], y[tr], l2=l2)
        oof[va] = pred_prob(X[va], b)
    return oof

# Build pair-level arrays for ALL, INT, STRICT INT
def build_pair_dataset(word_list, scope="ALL"):
    rows = []
    for wi_local, d in enumerate(word_list):
        L = d["L"]; w = d["w"]; si = d["si"]
        if L < 6: continue
        S = int(np.sum(w))
        last = int(w[-1])
        N8 = 0
        # exact b29_N % 8: sum(w) + 4*sum(w[-2::-2]) mod 8
        odd_from_end = int(np.sum(w[-2::-2]))
        N8 = (S + 4 * odd_from_end) % 8
        if scope == "ALL":
            pr = range(0, L - 5)
        elif scope == "INT":
            pr = range(0, L - 6)
        elif scope == "SINT":
            pr = range(1, L - 6)
        for p in pr:
            wp = int(w[p]); wq = int(w[p + 5])
            rows.append((d["wi"], si, L, S, last, N8, p, (L - 1) - (p + 5), int(p == 0 or p + 5 == L - 1), wp, wq, int(wp == wq)))
    arr = np.array(rows, dtype=np.int32)
    return {
        "wi": arr[:, 0], "si": arr[:, 1], "L": arr[:, 2], "S": arr[:, 3],
        "last": arr[:, 4], "N8": arr[:, 5], "p": arr[:, 6], "d_end": arr[:, 7],
        "is_bnd": arr[:, 8], "wp": arr[:, 9], "wq": arr[:, 10], "y": arr[:, 11].astype(np.float64),
    }

# ==============================================================================
# W39-A PART 1: OPUS 5.6 TEST A — RELABELING MAX-SCORE FOR H(w)=[S%4==0, l%8==5]
# ==============================================================================
print("\n" + "="*98)
print("W39-A1 (Opus 5.6 Test A): RELABELING MAX-SCORE FOR H(w) = [S%4==0 & w[-1]%8==5]")
print("="*98)

@njit
def compute_relabel_stats_numba(cnt_mat, last_arr, hits, pairs, pi):
    # Compute 4x4 (S%4 in 0..3, odd last%8 in {1,3,5,7}) + overall odd rate for each S%4
    h_cell = np.zeros((4, 4), dtype=np.float64)
    n_cell = np.zeros((4, 4), dtype=np.float64)
    h_s = np.zeros(4, dtype=np.float64)
    n_s = np.zeros(4, dtype=np.float64)
    # Also track specific pi(last) in {5, 13, 21, 15} inside S%4==0
    h_spec = np.zeros(4, dtype=np.float64)
    n_spec = np.zeros(4, dtype=np.float64)
    h_base = 0.0; n_base = 0.0
    nw = len(last_arr)
    for i in range(nw):
        np_i = pairs[i]
        if np_i == 0: continue
        S = 0
        for r in range(29):
            c = cnt_mat[i, r]
            if c > 0:
                S += c * pi[r]
        s4 = S & 3
        lv = pi[last_arr[i]]
        if (lv & 1) == 1:
            lm8 = lv & 7
            col = lm8 >> 1  # 1->0, 3->1, 5->2, 7->3
            hi = hits[i]
            h_cell[s4, col] += hi; n_cell[s4, col] += np_i
            h_s[s4] += hi; n_s[s4] += np_i
            if s4 == 0:
                if lv == 5: h_spec[0] += hi; n_spec[0] += np_i
                elif lv == 13: h_spec[1] += hi; n_spec[1] += np_i
                elif lv == 21: h_spec[2] += hi; n_spec[2] += np_i
                elif lv == 15: h_spec[3] += hi; n_spec[3] += np_i
                else: h_base += hi; n_base += np_i
    # Z-score of H(w) = [S%4==0, last%8==5] vs S%4==0 & other odd last
    def two_prop_z(h1, n1, h2, n2):
        if n1 < 5.0 or n2 < 5.0: return 0.0
        p = (h1 + h2) / (n1 + n2)
        if p <= 0.0 or p >= 1.0: return 0.0
        return (h1 / n1 - h2 / n2) / math.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2))

    z_H = two_prop_z(h_cell[0, 2], n_cell[0, 2], h_s[0] - h_cell[0, 2], n_s[0] - n_cell[0, 2])
    # Max over all 16 (s4 in 0..3, odd lm8 in {1,3,5,7}) predicates
    z_max16 = -1e9
    for s4 in range(4):
        for col in range(4):
            z = two_prop_z(h_cell[s4, col], n_cell[s4, col], h_s[s4] - h_cell[s4, col], n_s[s4] - n_cell[s4, col])
            if z > z_max16: z_max16 = z
    # Individual z-scores for {5,13,21} and {15} vs remaining odd S%4==0
    z_c = two_prop_z(h_spec[0], n_spec[0], h_base, n_base)
    z_p = two_prop_z(h_spec[1], n_spec[1], h_base, n_base)
    z_ng = two_prop_z(h_spec[2], n_spec[2], h_base, n_base)
    z_s15 = two_prop_z(h_spec[3], n_spec[3], h_base, n_base)
    score_3 = z_c + z_p + z_ng
    score_4 = score_3 + z_s15
    return z_H, z_max16, score_3, score_4, z_c, z_p, z_ng, z_s15, h_cell[0, 2], n_cell[0, 2], h_s[0] - h_cell[0, 2], n_s[0] - n_cell[0, 2], h_spec[0], n_spec[0], h_spec[1], n_spec[1], h_spec[2], n_spec[2], h_spec[3], n_spec[3], h_base, n_base

@njit
def run_relabel_perms_opus(cnt_mat, last_arr, hits, pairs, n_perms, seed):
    np.random.seed(seed)
    zH_null = np.zeros(n_perms, dtype=np.float64)
    zmax_null = np.zeros(n_perms, dtype=np.float64)
    sc3_null = np.zeros(n_perms, dtype=np.float64)
    sc4_null = np.zeros(n_perms, dtype=np.float64)
    pi = np.arange(29, dtype=np.int32)
    for k in range(n_perms):
        # Fisher-Yates shuffle
        for i in range(28, 0, -1):
            j = np.random.randint(0, i + 1)
            tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp
        res = compute_relabel_stats_numba(cnt_mat, last_arr, hits, pairs, pi)
        zH_null[k] = res[0]
        zmax_null[k] = res[1]
        sc3_null[k] = res[2]
        sc4_null[k] = res[3]
    return zH_null, zmax_null, sc3_null, sc4_null

def run_w39_a1_report(label, cnt_mat, last_arr, hits, pairs, n_perms=10000, seed=3901):
    id_pi = np.arange(29, dtype=np.int32)
    res = compute_relabel_stats_numba(cnt_mat, last_arr, hits, pairs, id_pi)
    zH, zmax, sc3, sc4, zc, zp, zng, zs15, hH, nH, hO, nO, hc, nc, hp, np_, hng, nng, hs, ns, hb, nb = res
    zH_n, zmax_n, sc3_n, sc4_n = run_relabel_perms_opus(cnt_mat, last_arr, hits, pairs, n_perms, seed)
    p_H_fixed = (1 + np.sum(zH_n >= zH)) / (1 + n_perms)
    p_H_max = (1 + np.sum(zmax_n >= zH)) / (1 + n_perms)
    p_sc3 = (1 + np.sum(sc3_n >= sc3)) / (1 + n_perms)
    p_sc4 = (1 + np.sum(sc4_n >= sc4)) / (1 + n_perms)
    print(f"  [{label}] ({n_perms:,} S_29 perms):")
    print(f"    H(w)=[S%4==0 & l%8==5]: {int(hH)}/{int(nH)} ({100*hH/max(1,nH):.2f}%) vs other odd S%4==0: {int(hO)}/{int(nO)} ({100*hO/max(1,nO):.2f}%) | z_H={zH:+.3f}")
    print(f"    Fixed p_H={p_H_fixed:.5f} | Max-16 GLOBAL p_max={p_H_max:.5f} (null 99th={np.percentile(zmax_n,99):.2f}, max={zmax_n.max():.2f})")
    print(f"    Cells (S%4==0, vs base {int(hb)}/{int(nb)}={100*hb/max(1,nb):.2f}%): "
          f"C(5)={int(hc)}/{int(nc)} ({100*hc/max(1,nc):.1f}%, z={zc:+.2f}), "
          f"P(13)={int(hp)}/{int(np_)} ({100*hp/max(1,np_):.1f}%, z={zp:+.2f}), "
          f"NG(21)={int(hng)}/{int(nng)} ({100*hng/max(1,nng):.1f}%, z={zng:+.2f}), "
          f"S(15)={int(hs)}/{int(ns)} ({100*hs/max(1,ns):.1f}%, z={zs15:+.2f})")
    print(f"    Sum-of-Z: score_3={sc3:+.2f} (p={p_sc3:.5f}, null99={np.percentile(sc3_n,99):.2f}) | score_4={sc4:+.2f} (p={p_sc4:.5f}, null99={np.percentile(sc4_n,99):.2f})")

# Positive control CTRL-A: inject lag-5 hits strictly under H_GP(w) on AD-81% synthetic corpus
rng = np.random.default_rng(3900)
ctrl_cnt = W_CNT.copy()
ctrl_last = W_LAST.copy()
ctrl_hits_int = np.zeros(nw6, dtype=np.int32)
ctrl_hits_all = np.zeros(nw6, dtype=np.int32)
for i in range(nw6):
    L = W_LEN[i]
    # Generate random AD-81% word with same L
    w = np.zeros(L, dtype=np.int32)
    w[0] = rng.integers(0, 29)
    for j in range(1, L):
        if rng.random() < 0.81:
            r = rng.integers(0, 28)
            w[j] = r if r < w[j - 1] else r + 1
        else:
            w[j] = rng.integers(0, 29)
    S = int(np.sum(w)); lv = int(w[-1])
    if (S % 4 == 0) and (lv % 8 == 5):
        # Inject lag-5 hits at ~25% rate WHILE preserving S%4==0 and w[-1]
        used = set()
        for p in range(0, L - 6):
            if rng.random() < 0.25:
                delta = int(w[p + 5] - w[p])
                w[p] = w[p + 5]
                used.add(p); used.add(p + 5)
                # Adjust an unused interior slot (or keep S%4==0 on final check)
                rem = delta % 4
                if rem != 0:
                    adj_pos = None
                    for q in range(0, L - 1):
                        if q not in used:
                            adj_pos = q; break
                    if adj_pos is not None:
                        if w[adj_pos] >= rem:
                            w[adj_pos] -= rem
                        else:
                            w[adj_pos] += (4 - rem)
                    # If no spare slot, revert only if S%4 broken
                    elif int(np.sum(w)) % 4 != 0:
                        w[p] = (w[p] - delta) % 29
    cnt = np.zeros(29, dtype=np.int32)
    for r in w: cnt[r] += 1
    ctrl_cnt[i] = cnt; ctrl_last[i] = w[-1]
    ctrl_hits_int[i] = sum(1 for p in range(0, max(0, L - 6)) if w[p] == w[p + 5])
    ctrl_hits_all[i] = sum(1 for p in range(0, L - 5) if w[p] == w[p + 5])

run_w39_a1_report("CTRL-A (true H_GP inject, INT)", ctrl_cnt, ctrl_last, ctrl_hits_int, W_PAIRS_INT, n_perms=2000, seed=3910)
run_w39_a1_report("LP2 INT (1,290p)", W_CNT, W_LAST, W_HITS_INT, W_PAIRS_INT, n_perms=10000, seed=3901)
run_w39_a1_report("LP2 ALL (2,106p)", W_CNT, W_LAST, W_HITS_ALL, W_PAIRS_ALL, n_perms=10000, seed=3902)

# Held-out H1 (Sec 0..6) vs H2 (Sec 7..13) breakdown for H(w) & C, P, NG, S
print("\n  [Two-Half Split Check for H(w)=[S%4==0 & l%8==5] (INT pairs)]")
for hname, mask in [("H1 (Sec 0..6)", W_SEC <= 6), ("H2 (Sec 7..13)", W_SEC >= 7)]:
    res = compute_relabel_stats_numba(W_CNT[mask], W_LAST[mask], W_HITS_INT[mask], W_PAIRS_INT[mask], np.arange(29, dtype=np.int32))
    zH, _, sc3, sc4, zc, zp, zng, zs15, hH, nH, hO, nO, hc, nc, hp, np_, hng, nng, hs, ns, hb, nb = res
    print(f"    {hname}: H={int(hH)}/{int(nH)} ({100*hH/max(1,nH):.1f}%) vs other odd S0={int(hO)}/{int(nO)} ({100*hO/max(1,nO):.1f}%) | z_H={zH:+.2f} | "
          f"C={int(hc)}/{int(nc)}, P={int(hp)}/{int(np_)}, NG={int(hng)}/{int(nng)}, S15={int(hs)}/{int(ns)} | base={int(hb)}/{int(nb)}")

# ==============================================================================
# W39-A PART 2: GPT-6.3 TEST B — CV LOG-LOSS TRANSPORTABILITY ACROSS RELABELINGS
# ==============================================================================
print("\n" + "="*98)
print("W39-A2 (GPT-6.3 Test B): 14-FOLD SECTION CV LOG-LOSS TRANSPORTABILITY (GP vs RELABELING LADDER)")
print("="*98)

def make_pair_relabel_arrays(word_list, scope="INT"):
    wi_l, si_l, L_l, p_l, y_l, wp_l, wq_l = [], [], [], [], [], [], []
    # map wi_local -> index in w6
    for i, d in enumerate(word_list):
        if d["L"] < 6: continue
        L = d["L"]; w = d["w"]
        pr = range(0, L - 5) if scope == "ALL" else range(0, L - 6)
        for p in pr:
            wi_l.append(i); si_l.append(d["si"]); L_l.append(L); p_l.append(p)
            wp_l.append(int(w[p])); wq_l.append(int(w[p + 5]))
            y_l.append(1.0 if w[p] == w[p + 5] else 0.0)
    return {
        "widx": np.array(wi_l, dtype=np.int32),
        "si": np.array(si_l, dtype=np.int32),
        "L": np.array(L_l, dtype=np.float64),
        "y": np.array(y_l, dtype=np.float64),
    }

def cv_gain_for_pi(pi, cnt_mat, last_arr, pdata, ll_base, l2=2.0):
    S_w = cnt_mat @ pi
    last_w = pi[last_arr]
    widx = pdata["widx"]
    S = S_w[widx]; last = last_w[widx]
    s2 = (S & 1).astype(np.float64)
    s4_0 = ((S & 3) == 0).astype(np.float64)
    l2v = (last & 1).astype(np.float64)
    m8_5 = ((last & 7) == 5).astype(np.float64)
    L = (pdata["L"] - 7.5) / 2.0
    X = np.column_stack([np.ones(len(S)), L, s2, l2v, s4_0, s4_0 * l2v, m8_5])
    oof = section_cv_preds(X, pdata["y"], pdata["si"], l2=l2)
    return ll_base - mean_logloss(pdata["y"], oof)

def sample_class_perm(rng, mod_k):
    pi = np.arange(29, dtype=np.int32)
    if mod_k == 0:
        return rng.permutation(29).astype(np.int32)
    for r in range(mod_k):
        idx = np.where((np.arange(29) % mod_k) == r)[0]
        pi[idx] = rng.permutation(idx)
    return pi

def run_transportability(label, cnt_mat, last_arr, pdata, n_full=1000, n_par=1000, n_m4=1000, seed=3920):
    rng = np.random.default_rng(seed)
    L = (pdata["L"] - 7.5) / 2.0
    Xb = np.column_stack([np.ones(len(L)), L])
    ll_base = mean_logloss(pdata["y"], section_cv_preds(Xb, pdata["y"], pdata["si"], l2=2.0))
    id_pi = np.arange(29, dtype=np.int32)
    dcv_gp = cv_gain_for_pi(id_pi, cnt_mat, last_arr, pdata, ll_base)
    print(f"  [{label}] ll_base={ll_base:.5f} | GP 0..28 dCV={dcv_gp:+.5f}")
    for cname, mod_k, n_it in [("full (S_29)", 0, n_full), ("parity (mod 2)", 2, n_par), ("mod4 (fixed K)", 4, n_m4), ("mod8 (sanity)", 8, 100)]:
        vals = np.array([cv_gain_for_pi(sample_class_perm(rng, mod_k), cnt_mat, last_arr, pdata, ll_base) for _ in range(n_it)])
        p = (1 + np.sum(vals >= dcv_gp - 1e-12)) / (1 + n_it)
        print(f"    {cname:16s} (N={n_it:4d}): null mean={vals.mean():+.5f}, 99th={np.percentile(vals,99):+.5f}, max={vals.max():+.5f} | p_MC={p:.5f}")

pdata_int = make_pair_relabel_arrays(w6, scope="INT")
# Controls B1 (true arith) & B2 (pure positional repair)
pdata_b1 = {"widx": pdata_int["widx"], "si": pdata_int["si"], "L": pdata_int["L"],
            "y": np.concatenate([np.array([1.0 if False else 0.0], dtype=np.float64)[:0]])}
# Rebuild aligned y for CTRL-B1 & CTRL-B2
y_b1 = []; y_b2 = []
rng_b = np.random.default_rng(3921)
for i, d in enumerate(w6):
    L = d["L"]; w = d["w"]
    S = int(np.sum(w)); lv = int(w[-1])
    for p in range(0, L - 6):
        prob_b1 = 0.25 if (S % 4 == 0 and lv % 8 == 5) else (0.09 if (S % 2 == 0 and lv % 2 == 1) else (0.01 if (S % 2 == 1 and lv % 2 == 0) else 0.04))
        prob_b2 = 0.22 if p == 0 else 0.02
        y_b1.append(1.0 if rng_b.random() < prob_b1 else 0.0)
        y_b2.append(1.0 if rng_b.random() < prob_b2 else 0.0)
pdata_b1 = dict(pdata_int); pdata_b1["y"] = np.array(y_b1, dtype=np.float64)
pdata_b2 = dict(pdata_int); pdata_b2["y"] = np.array(y_b2, dtype=np.float64)

run_transportability("CTRL-B1 (true GP arith)", W_CNT, W_LAST, pdata_b1, n_full=400, n_par=400, n_m4=400, seed=3922)
run_transportability("CTRL-B2 (pos-only repair)", W_CNT, W_LAST, pdata_b2, n_full=400, n_par=400, n_m4=400, seed=3923)
run_transportability("LP2 INT (1,290p)", W_CNT, W_LAST, pdata_int, n_full=1500, n_par=1500, n_m4=1500, seed=3924)

# ==============================================================================
# W39-B: M_alg VS M_pos / M_filt (14-FOLD CV + WORD BOOTSTRAP + MODE-C NULL)
# ==============================================================================
print("\n" + "="*98)
print("W39-B (Opus 5.6 Test B + GPT-6.3 Test A): M_alg (WHOLE-WORD) vs M_pos / M_filt (POSITIONAL)")
print("="*98)

def build_design_matrices(pd):
    n = len(pd["y"])
    ones = np.ones(n)
    L = (pd["L"] - 7.5) / 2.0
    s2 = (pd["S"] % 2).astype(np.float64)
    l2 = (pd["last"] % 2).astype(np.float64)
    s4_0 = ((pd["S"] % 4) == 0).astype(np.float64)
    hot = ((pd["S"] % 2 == 0) & (pd["last"] % 2 == 1)).astype(np.float64)
    cold = ((pd["S"] % 2 == 1) & (pd["last"] % 2 == 0)).astype(np.float64)
    K = ((pd["S"] % 4 == 0) & (pd["last"] % 2 == 1)).astype(np.float64)
    m8_5 = ((pd["last"] % 8) == 5).astype(np.float64)

    p_norm = (pd["p"] - 1.5) / 1.5
    dend_norm = (pd["d_end"] - 1.5) / 1.5
    is_bnd = pd["is_bnd"].astype(np.float64)
    wp_odd = (pd["wp"] % 2).astype(np.float64)
    wq_odd = (pd["wq"] % 2).astype(np.float64)
    sec_norm = (pd["si"] - 6.5) / 4.0

    X_base = np.column_stack([ones, L])
    X_alg_nom8 = np.column_stack([ones, L, s2, l2, s4_0, hot, cold, K])
    X_alg = np.column_stack([ones, L, s2, l2, s4_0, hot, cold, K, m8_5])
    X_pos_only = np.column_stack([ones, L, p_norm, dend_norm, is_bnd, wp_odd, wq_odd, sec_norm])
    X_pos_clean = np.column_stack([X_alg, p_norm, dend_norm, is_bnd])
    X_pos_full = np.column_stack([X_alg, p_norm, dend_norm, is_bnd, wp_odd, wq_odd, sec_norm])
    X_filt_int = np.column_stack([X_alg, L * p_norm, is_bnd * s2, is_bnd * l2])
    return {
        "M_base": X_base,
        "M_alg_no_m8": X_alg_nom8,
        "M_alg": X_alg,
        "M_pos_only": X_pos_only,
        "M_pos_clean": X_pos_clean,
        "M_pos_full": X_pos_full,
        "M_filt_int": X_filt_int,
    }

def evaluate_w39b(label, pd, l2=2.0, B_boot=2000, seed=3930):
    rng = np.random.default_rng(seed)
    mats = build_design_matrices(pd)
    y = pd["y"]; secs = pd["si"]; wi = pd["wi"]
    oofs = {}
    lls = {}
    print(f"\n  [{label}] (n_pairs={len(y)}, hits={int(y.sum())}, rate={100*y.mean():.2f}%)")
    for name, X in mats.items():
        oof = section_cv_preds(X, y, secs, l2=l2)
        oofs[name] = oof
        lls[name] = mean_logloss(y, oof)
        print(f"    {name:14s} (k={X.shape[1]:2d}): 14-fold CV_LL = {lls[name]:.5f} (gain vs base = {lls['M_base']-lls[name]:+.5f})")

    # Key contrast: dLL = CV(M_alg) - CV(M_pos)  (>0 means positional/filter BEATS algebraic!)
    uniq_w = np.unique(wi)
    w_to_idx = {}
    for idx, w_id in enumerate(wi):
        w_to_idx.setdefault(int(w_id), []).append(idx)
    w_groups = [np.array(w_to_idx[int(u)], dtype=np.int32) for u in uniq_w]
    nw = len(w_groups)

    def ll_vec(p):
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

    l_alg = ll_vec(oofs["M_alg"])
    h1 = secs <= 6; h2 = secs >= 7
    for cname in ["M_pos_clean", "M_pos_full", "M_filt_int"]:
        l_cmp = ll_vec(oofs[cname])
        diff = l_alg - l_cmp  # >0 => cmp beats M_alg
        d_all = float(np.mean(diff))
        d_h1 = float(np.mean(diff[h1])); d_h2 = float(np.mean(diff[h2]))
        # Word-cluster bootstrap
        w_sum = np.array([diff[g].sum() for g in w_groups])
        w_cnt = np.array([len(g) for g in w_groups], dtype=np.float64)
        bs = np.empty(B_boot, dtype=np.float64)
        for b in range(B_boot):
            pick = rng.integers(0, nw, size=nw)
            bs[b] = w_sum[pick].sum() / w_cnt[pick].sum()
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"    dLL(M_alg - {cname:11s}) = {d_all:+.5f} | 95% word-boot CI [{lo:+.5f}, {hi:+.5f}] | H1={d_h1:+.5f}, H2={d_h2:+.5f}")

    # Also M_alg vs M_base bootstrap
    l_base = ll_vec(oofs["M_base"])
    diff_ab = l_base - l_alg  # >0 => M_alg beats M_base
    w_sum = np.array([diff_ab[g].sum() for g in w_groups])
    w_cnt = np.array([len(g) for g in w_groups], dtype=np.float64)
    bs = np.array([w_sum[p].sum() / w_cnt[p].sum() for p in (rng.integers(0, nw, size=nw) for _ in range(B_boot))])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"    dLL(M_base - M_alg     ) = {float(np.mean(diff_ab)):+.5f} | 95% word-boot CI [{lo:+.5f}, {hi:+.5f}] | H1={float(np.mean(diff_ab[h1])):+.5f}, H2={float(np.mean(diff_ab[h2])):+.5f}")

    # Calibration of UHOT / K / COLD / NEUT on held-out folds
    S = pd["S"]; last = pd["last"]; N8 = pd["N8"]
    masks = [
        ("UHOT", (N8 == 4) & (last % 2 == 1)),
        ("K", (S % 4 == 0) & (last % 2 == 1)),
        ("COLD", (S % 2 == 1) & (last % 2 == 0)),
        ("NEUT", ~(((S % 4 == 0) & (last % 2 == 1)) | ((S % 2 == 1) & (last % 2 == 0)))),
    ]
    print("    Held-out calibration (Obs | M_alg | M_pos_full):")
    for mname, mm in masks:
        print(f"      {mname:5s} (n={int(mm.sum()):4d}): obs={100*y[mm].mean():5.2f}% | M_alg={100*oofs['M_alg'][mm].mean():5.2f}% | M_pos_full={100*oofs['M_pos_full'][mm].mean():5.2f}%")

# Build real LP2 datasets
pd_all = build_pair_dataset(words, scope="ALL")
pd_int = build_pair_dataset(words, scope="INT")
pd_sint = build_pair_dataset(words, scope="SINT")

# Positive controls for W39-B on exact LP2 shape (INT, 1,290 pairs)
rng_c = np.random.default_rng(3931)
pd_ctrl_alg = dict(pd_int)
p_alg = np.where((pd_int["S"] % 4 == 0) & (pd_int["last"] % 8 == 5), 0.28,
        np.where((pd_int["S"] % 4 == 0) & (pd_int["last"] % 2 == 1), 0.12,
        np.where((pd_int["S"] % 2 == 1) & (pd_int["last"] % 2 == 0), 0.01, 0.04)))
pd_ctrl_alg["y"] = (rng_c.random(len(p_alg)) < p_alg).astype(np.float64)

pd_ctrl_pos = dict(pd_int)
p_pos = np.where(pd_int["p"] == 0, 0.18, np.where(pd_int["d_end"] == 1, 0.005, 0.02))
pd_ctrl_pos["y"] = (rng_c.random(len(p_pos)) < p_pos).astype(np.float64)

evaluate_w39b("CTRL-ALG (pure numeric injection, INT)", pd_ctrl_alg, l2=2.0, B_boot=1000, seed=3932)
evaluate_w39b("CTRL-POS (pure positional repair, INT)", pd_ctrl_pos, l2=2.0, B_boot=1000, seed=3933)
evaluate_w39b("LP2 ALL (2,106p)", pd_all, l2=2.0, B_boot=2000, seed=3934)
evaluate_w39b("LP2 INT (1,290p)", pd_int, l2=2.0, B_boot=2000, seed=3935)
evaluate_w39b("LP2 STRICT INT (731p)", pd_sint, l2=2.0, B_boot=2000, seed=3936)

# Mode-C conditional permutation check specifically on positional gain (d_end, p, is_bnd)
print("\n  [Mode-C Conditional Permutation Null for Positional Gain inside Real LP2 (INT, 1,290p)]")
@njit
def mode_c_pos_null(flat, starts, lens, n_perms, seed):
    # Preserve multiset, w[0], w[-1], D1=0/1 avoidance, and N%8 (swap only same parity-from-end slots!)
    np.random.seed(seed)
    n_seg = len(lens)
    p_obs_bnd = 0.0; n_obs_bnd = 0.0
    p_obs_in = 0.0; n_obs_in = 0.0
    # First pass observed
    for si in range(n_seg):
        st = starts[si]; L = lens[si]
        if L < 7: continue
        for p in range(0, L - 6):
            hit = 1.0 if flat[st + p] == flat[st + p + 5] else 0.0
            if p == 0:
                p_obs_bnd += hit; n_obs_bnd += 1.0
            else:
                p_obs_in += hit; n_obs_in += 1.0
    obs_diff = (p_obs_bnd / n_obs_bnd) - (p_obs_in / n_obs_in)
    # Build working copy
    work = flat.copy()
    diffs = np.zeros(n_perms, dtype=np.float64)
    for k in range(n_perms):
        pb = 0.0; pi_ = 0.0
        for si in range(n_seg):
            st = starts[si]; L = lens[si]
            if L < 7: continue
            # Random same-parity-from-end swaps preserving w[0], w[-1] and no new doublets
            for _ in range(L * 2):
                a = 1 + np.random.randint(0, L - 2)
                b = 1 + np.random.randint(0, L - 2)
                if a == b: continue
                if ((L - 1 - a) & 1) != ((L - 1 - b) & 1): continue
                va = work[st + a]; vb = work[st + b]
                if va == vb: continue
                # Exact local D1 preservation: count adj equalities before vs after swap
                d1_b = 0
                for j in range(st, st + L - 1):
                    if work[j] == work[j + 1]: d1_b += 1
                work[st + a] = vb; work[st + b] = va
                d1_a = 0
                for j in range(st, st + L - 1):
                    if work[j] == work[j + 1]: d1_a += 1
                if d1_a != d1_b:
                    work[st + a] = va; work[st + b] = vb
            for p in range(0, L - 6):
                if work[st + p] == work[st + p + 5]:
                    if p == 0: pb += 1.0
                    else: pi_ += 1.0
        diffs[k] = (pb / n_obs_bnd) - (pi_ / n_obs_in)
    return obs_diff, p_obs_bnd / n_obs_bnd, p_obs_in / n_obs_in, diffs

flat_w = np.concatenate([d["w"] for d in w6]).astype(np.int32)
starts_w = np.zeros(len(w6), dtype=np.int32)
lens_w = np.array([d["L"] for d in w6], dtype=np.int32)
pos_cur = 0
for i, L in enumerate(lens_w):
    starts_w[i] = pos_cur; pos_cur += L

obs_d, p_b, p_in, mc_d = mode_c_pos_null(flat_w, starts_w, lens_w, 2000, 3940)
p_mc_pos = (1 + np.sum(np.abs(mc_d) >= abs(obs_d))) / (1 + len(mc_d))
print(f"    p==0 vs p>=1 (INT): p==0={100*p_b:.2f}%, p>=1={100*p_in:.2f}%, diff={100*obs_d:+.2f}pp | Mode-C null={100*mc_d.mean():+.2f}±{100*mc_d.std():.2f}pp | p_2s={p_mc_pos:.4f}")

print(f"\n[DONE] Wave 39 (Round-4 Discriminating Suite) completed in {time.time() - t0:.2f}s.")
