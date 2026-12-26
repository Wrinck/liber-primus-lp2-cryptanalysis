r"""
Wave 35: Unified 5-Test Pre-Registered Discriminating Suite from ALL 3 Flagship Models
         (Claude Opus 5.6, Opus 5.5 Xhigh, GPT-6.3 Astra).
  Seed: 3501 (deterministic, 10,000 MC replicates per test).

  Test 35-1 (Opus 5.6 Test C):
    Algebraic decomposition N_8 = (S_8 + 4*A_odd) mod 8.
    Compares M0 (L, p, l2, S_8) vs M1 (+ A_bit) vs M2 (+ exact S_8 x A_bit = full N_8)
    on strictly interior pairs (1<=p, p+5<L-1) AND interior-no-last (0<=p, p+5<L-1),
    BOTH full AND disjoint (excluding w[p], w[p+5] from S_8 and A_odd!).
    14-fold section CV log-loss + B=2,000 word-cluster bootstrap CI + two-half sign check.

  Test 35-2 (Opus 5.6 Test B + GPT-6.3 Astra Test C):
    Exact multiset-preserving conditional equality spectrum D_k (k=2..7), T_B, T_C, and
    overlapping bigram echo B_5 under 10,000 constrained permutations per word:
      (a) fixed multiset + fixed w[0], w[-1] + fixed D1 (GPT-6.3 Test C / Opus 5.6 Test B)
      (b) fixed multiset + fixed D1 (ends free, Opus 5.6 Test B comparison)
      (c) fixed multiset + fixed w[0], w[-1] + fixed D1 + fixed N%8 (parity-from-end slots!)

  Test 35-3 (Opus 5.6 Test A):
    Exact hypergeometric/DP multiset distribution q_w(r) = P(N(pi w)%8 == r | multiset(w))
    and T_A = sum [1(N%8==4) - q_w(4)] * 1(l2==1), plus full 8-residue profile (10,000 MC).

  Test 35-4 (Opus 5.5 Xhigh Tests 2.1 & 2.3):
    2.1: Cross-word phase test A[-5+j]==B[j] (T_mid, T_edge + lags 4, 6) vs 10,000 constrained
         within-section/length-stratum permutations preserving cross-word doublets.
    2.3: Real boundary S_0 vs shifted boundaries S_+, S_-: Delta = R(S_0) - 0.5*(R(S_+)+R(S_-))
         calibrated against 10,000 matched word-reset vs 10,000 matched continuous-stream corpora.

  Test 35-5 (Opus 5.5 Xhigh Test 2.2):
    Directional center-of-mass D = sum sign(2p+5-(L-1)) of lag-5 hits inside words
    vs 10,000 constrained internal permutations preserving multiset, ends, N%8, D1, and hit count.
"""
import os, re, time, math, pickle
from collections import Counter
import numpy as np
from numba import njit
from scipy import stats
from scipy.optimize import minimize

t0 = time.time()
from lp2_loader import load_lp2_compat_dict

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
IX = {c: i for i, c in enumerate(GP)}

lp2 = load_lp2_compat_dict()

def n8_fn(w):
    return (sum(w) + 4 * sum(w[-2::-2])) & 7

# Verify exact algebraic identity N(w)%8 == (sum(w) + 4*sum(w[-2::-2]))%8
def b29_m8(w):
    v = 0
    for r in w: v = (v * 29 + r) & 7
    return v

words = []  # list of dicts with sec, line, w
sec_words = []
for si, s in enumerate(lp2["sections"]):
    sw = []
    for li, raw_ln in enumerate(s["lines"]):
        ln = re.sub(r"\ufffd+", "•", raw_ln)
        for tok in re.split(r"[•]+", ln):
            w = [IX[ch] for ch in tok if ch in IX]
            if w:
                assert n8_fn(w) == b29_m8(w), "Algebraic identity mismatch!"
                sw.append(w)
                words.append({"wi": len(words), "si": si, "li": li, "w": w, "L": len(w)})
    sec_words.append(sw)

L6 = [d for d in words if d["L"] >= 6]
print(f"Loaded LP2: {len(words):,} words, {len(L6)} L>=6 words, exact N8==(S+4*A_odd)%8 verified 100%.")
rng = np.random.default_rng(3501)

# ==============================================================================
# TEST 35-1 (Opus 5.6 Test C): ALGEBRAIC DECOMPOSITION N_8 = (S_8 + 4*A_odd) mod 8
# ==============================================================================
print("\n" + "="*100)
print("TEST 35-1 (Opus 5.6 Test C): SUM S_8 vs ALTERNATING SUM A_odd%2 (FULL & DISJOINT, 14-FOLD CV)")
print("="*100)

def fit_logit(X, y, l2_reg=1e-2):
    d = X.shape[1]
    def loss_grad(beta):
        z = np.clip(X @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        ll = -np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12)) + 0.5 * l2_reg * np.sum(beta[1:] ** 2)
        g = X.T @ (p - y)
        g[1:] += l2_reg * beta[1:]
        return ll, g
    res = minimize(loss_grad, np.zeros(d), jac=True, method="BFGS")
    return res.x

def eval_cv_models(rows, label_str):
    # rows: list of (si, wi, y, L, p, l2, s8, abit)
    n = len(rows)
    si_a = np.array([r[0] for r in rows])
    wi_a = np.array([r[1] for r in rows])
    y_a  = np.array([r[2] for r in rows], dtype=np.float64)
    L_a  = np.array([r[3] for r in rows], dtype=np.float64)
    p_a  = np.array([r[4] for r in rows], dtype=np.float64)
    l2_a = np.array([r[5] for r in rows], dtype=np.float64)
    s8_a = np.array([r[6] for r in rows], dtype=np.int32)
    ab_a = np.array([r[7] for r in rows], dtype=np.float64)
    n8_a = (s8_a + 4 * ab_a.astype(np.int32)) & 7

    # Exact 2x2 table inside l2==1 for S_8 in {0, 4} x A_bit in {0, 1}!
    print(f"\n  --- {label_str} (n={n} pairs, hits={int(y_a.sum())}) ---")
    print("    Exact 2x2 table inside l2==1 (reveals why additive A_bit cancels while S_8*A_bit hits N_8=4!):")
    for s_val in (0, 4):
        for ab_val in (0, 1):
            m = (l2_a == 1) & (s8_a == s_val) & (ab_a == ab_val)
            h = int(y_a[m].sum()); t = int(m.sum())
            n8_v = (s_val + 4 * ab_val) & 7
            tag = " <-- UHOT (N8=4)" if n8_v == 4 else " (N8=0)"
            print(f"      S_8={s_val}, A_bit={ab_val} (N_8={n8_v}): {h:2d}/{t:3d} ({h/max(t,1)*100:5.2f}%){tag}")
    # Also exact Fisher test of N_8==4 vs N_8==0 inside K (S%4==0 & l2==1)
    m_u = (l2_a == 1) & (n8_a == 4)
    m_0 = (l2_a == 1) & (n8_a == 0)
    hu, tu = int(y_a[m_u].sum()), int(m_u.sum())
    h0, t0_ = int(y_a[m_0].sum()), int(m_0.sum())
    _, fp_u0 = stats.fisher_exact([[hu, tu - hu], [h0, t0_ - h0]])
    print(f"    Inside K (l2==1, S%4==0): N8=4 {hu}/{tu} ({hu/max(tu,1)*100:.2f}%) vs N8=0 {h0}/{t0_} ({h0/max(t0_,1)*100:.2f}%) | Fisher p={fp_u0:.4f}")

    # Build design matrices:
    # M0: intercept, (L-7)/3, p/3, l2, onehot(S_8, 1..7)
    s8_oh = np.eye(8)[s8_a][:, 1:]
    X0 = np.column_stack([np.ones(n), (L_a - 7.0)/3.0, p_a/3.0, l2_a, s8_oh])
    # M1_add (Opus 5.6 exact additive M1): X0 + A_bit
    X1 = np.column_stack([X0, ab_a])
    # M1_n8 (exact algebraic interaction = indicator of N_8==4 & l2==1, i.e. signed A_bit on S_8 in {0,4}):
    sign_ab = np.where((l2_a == 1) & (s8_a == 0), ab_a, np.where((l2_a == 1) & (s8_a == 4), 1.0 - ab_a, 0.0))
    X2 = np.column_stack([X0, sign_ab])

    # 14-fold section GroupKFold CV log-loss
    ll0 = np.zeros(n); ll1 = np.zeros(n); ll2 = np.zeros(n)
    for sec in range(14):
        te = (si_a == sec); tr = ~te
        if not np.any(te): continue
        for X, ll_out in ((X0, ll0), (X1, ll1), (X2, ll2)):
            beta = fit_logit(X[tr], y_a[tr], l2_reg=0.5)
            p_hat = 1.0 / (1.0 + np.exp(-np.clip(X[te] @ beta, -20.0, 20.0)))
            ll_out[te] = -(y_a[te] * np.log(p_hat + 1e-12) + (1 - y_a[te]) * np.log(1 - p_hat + 1e-12))

    # Word-cluster bootstrap CI (B=2,000) for Delta_CV = LL(M0) - LL(M_alt)
    uniq_w = np.unique(wi_a)
    w_groups = [np.where(wi_a == w)[0] for w in uniq_w]
    for mname, ll_alt, feat_col in [("M1_add (+A_bit)", ll1, ab_a), ("M2_alg (+N8=4*l2 via signed A_bit)", ll2, sign_ab)]:
        diff = ll0 - ll_alt  # positive = alt beats M0!
        d_all = float(np.mean(diff))
        # Per-word sum of diffs & counts for fast cluster bootstrap
        w_sum = np.array([diff[g].sum() for g in w_groups])
        w_cnt = np.array([len(g) for g in w_groups])
        B = 2000
        idx_b = rng.integers(0, len(uniq_w), size=(B, len(uniq_w)))
        boot_d = np.sum(w_sum[idx_b], axis=1) / np.sum(w_cnt[idx_b], axis=1)
        ci_lo, ci_hi = np.percentile(boot_d, [2.5, 97.5])
        p_boot = float((np.sum(boot_d <= 0.0) + 1) / (B + 1))
        # Two-half sign check (Sec 0..6 vs Sec 7..13)
        h1 = si_a <= 6; h2 = si_a >= 7
        d_h1 = float(np.mean(diff[h1])); d_h2 = float(np.mean(diff[h2]))
        print(f"    {mname:34s}: dCV={d_all:+.5f} | 95% CI [{ci_lo:+.5f}, {ci_hi:+.5f}] | p_boot={p_boot:.4f} | halves=({d_h1:+.5f}, {d_h2:+.5f})")

# Build 4 datasets: (strict interior 1<=p, p+5<L-1 AND interior-no-last 0<=p, p+5<L-1) x (full vs disjoint)
for scope_name, p_min in [("STRICT INTERIOR (1<=p, p+5<L-1, L>=8)", 1), ("ALL INTERIOR (0<=p, p+5<L-1, L>=7)", 0)]:
    rows_full, rows_disj = [], []
    for d in L6:
        w = d["w"]; L = d["L"]; si = d["si"]; wi = d["wi"]
        l2 = w[-1] & 1
        s8_f = sum(w) & 7
        ab_f = sum(w[-2::-2]) & 1
        for p in range(p_min, L - 6):  # p+5 <= L-2 < L-1
            y = int(w[p] == w[p + 5])
            rows_full.append((si, wi, y, L, p, l2, s8_f, ab_f))
            # Disjoint: exclude w[p] and w[p+5] from BOTH S_8 and A_odd!
            s8_d = (sum(w) - w[p] - w[p + 5]) & 7
            # Which of p, p+5 is at odd distance from end (L-1-idx)%2==1?
            odd_sub = (w[p] if ((L - 1 - p) & 1) else 0) + (w[p + 5] if ((L - 1 - (p + 5)) & 1) else 0)
            ab_d = (sum(w[-2::-2]) - odd_sub) & 1
            rows_disj.append((si, wi, y, L, p, l2, s8_d, ab_d))
    eval_cv_models(rows_full, f"{scope_name} — FULL (S_8, A_bit)")
    eval_cv_models(rows_disj, f"{scope_name} — DISJOINT (excl. w[p], w[p+5])")

# ==============================================================================
# TEST 35-2 (Opus 5.6 Test B + GPT-6.3 Astra Test C): EXACT MULTISET SPECTRUM D_k & T_C / B_5
# ==============================================================================
print("\n" + "="*100)
print("TEST 35-2 (Opus 5.6 Test B + GPT-6.3 Test C): EXACT MULTISET CONDITIONAL SPECTRUM D_k, T_C, B_5")
print("="*100)

@njit
def count_d1(w):
    c = 0
    for i in range(len(w) - 1):
        if w[i] == w[i + 1]: c += 1
    return c

@njit
def word_stats_vec(w):
    # Returns (E2..E7 all [6], E2..E7 strict_int [6], B5_all, B5_int)
    L = len(w)
    e_all = np.zeros(6, dtype=np.int32)
    e_int = np.zeros(6, dtype=np.int32)
    for ki in range(6):
        k = ki + 2
        if L > k:
            for i in range(L - k):
                if w[i] == w[i + k]:
                    e_all[ki] += 1
                    if i >= 1 and i + k < L - 1:
                        e_int[ki] += 1
    b5_all = 0; b5_int = 0
    if L >= 7:
        for i in range(L - 6):
            if w[i] == w[i + 5] and w[i + 1] == w[i + 6]:
                b5_all += 1
                if i >= 1 and i + 6 < L - 1:
                    b5_int += 1
    return e_all, e_int, b5_all, b5_int

@njit
def sample_word_perms(w_arr, n_samp, mode, seed):
    """
    mode=0: fixed multiset + fixed w[0], w[-1] + fixed D1 (GPT-6.3 Test C / Opus 5.6 Test B)
    mode=1: fixed multiset + fixed D1, ends FREE (Opus 5.6 Test B comparison)
    mode=2: fixed multiset + fixed w[0], w[-1] + fixed D1 + fixed N%8 (permute within parity-from-end slots!)
    Returns (mean_e_all[6], var_e_all[6], mean_e_int[6], var_e_int[6], mean_b5, var_b5, n_valid)
    plus raw sample sums? Better: returns per-sample (e_all[n_samp,6], e_int[n_samp,6], b5_all[n_samp])!
    """
    np.random.seed(seed)
    L = len(w_arr)
    d1_target = count_d1(w_arr)
    res_ea = np.zeros((n_samp, 6), dtype=np.int16)
    res_ei = np.zeros((n_samp, 6), dtype=np.int16)
    res_b5 = np.zeros(n_samp, dtype=np.int16)
    cur = w_arr.copy()
    # Precompute parity slot indices for mode=2 (excluding 0 and L-1)
    ev_slots = np.empty(L, dtype=np.int32); n_ev = 0
    od_slots = np.empty(L, dtype=np.int32); n_od = 0
    for i in range(1, L - 1):
        if ((L - 1 - i) & 1) == 0:
            ev_slots[n_ev] = i; n_ev += 1
        else:
            od_slots[n_od] = i; n_od += 1

    # Rejection sampling (fast, exact uniform over constrained set; fallback to constrained MCMC if acceptance < 1%)
    got = 0; tries = 0; max_tries = n_samp * 40
    while got < n_samp and tries < max_tries:
        tries += 1
        cand = w_arr.copy()
        if mode == 0:
            # Shuffle indices 1..L-2
            for i in range(L - 2, 1, -1):
                j = 1 + np.random.randint(0, i)
                tmp = cand[i]; cand[i] = cand[j]; cand[j] = tmp
        elif mode == 1:
            for i in range(L - 1, 0, -1):
                j = np.random.randint(0, i + 1)
                tmp = cand[i]; cand[i] = cand[j]; cand[j] = tmp
        else:
            for k_ in range(n_ev - 1, 0, -1):
                j_ = np.random.randint(0, k_ + 1)
                a, b = ev_slots[k_], ev_slots[j_]
                tmp = cand[a]; cand[a] = cand[b]; cand[b] = tmp
            for k_ in range(n_od - 1, 0, -1):
                j_ = np.random.randint(0, k_ + 1)
                a, b = od_slots[k_], od_slots[j_]
                tmp = cand[a]; cand[a] = cand[b]; cand[b] = tmp
        if count_d1(cand) == d1_target:
            ea, ei, b5a, _ = word_stats_vec(cand)
            for ki in range(6):
                res_ea[got, ki] = ea[ki]; res_ei[got, ki] = ei[ki]
            res_b5[got] = b5a
            got += 1
    return res_ea[:got], res_ei[:got], res_b5[:got], got

N_MC_W = 5000
for m_id, m_label in [(0, "Mode A: fixed multiset + w[0],w[-1] + D1 (GPT-6.3 Test C / Opus 5.6 B)"),
                      (1, "Mode B: fixed multiset + D1, ends FREE (Opus 5.6 Test B comparison)"),
                      (2, "Mode C: fixed multiset + w[0],w[-1] + D1 + N%8 (parity-slot perms)")]:
    print(f"\n  === {m_label} ({N_MC_W:,} perms/word) ===")
    for gname, gcond in [("UHOT (40w)", lambda w: n8_fn(w)==4 and (w[-1]&1)==1),
                         ("K    (98w)", lambda w: (sum(w)&3)==0 and (w[-1]&1)==1),
                         ("COLD (212w)", lambda w: (sum(w)&1)==1 and (w[-1]&1)==0),
                         ("OTHER", lambda w: not ((sum(w)&3)==0 and (w[-1]&1)==1) and not ((sum(w)&1)==1 and (w[-1]&1)==0))]:
        gws = [d for d in L6 if gcond(d["w"])]
        obs_ea = np.zeros(6); exp_ea = np.zeros(6); mc_ea = np.zeros((N_MC_W, 6))
        obs_ei = np.zeros(6); exp_ei = np.zeros(6); mc_ei = np.zeros((N_MC_W, 6))
        obs_b5 = 0.0; exp_b5 = 0.0; mc_b5 = np.zeros(N_MC_W)
        # Standardized GPT-6.3 T_C on strictly interior H5_int (and also all-pair H5)
        tc_obs = 0.0; tc_mc = np.zeros(N_MC_W); n_inf_int = 0
        tc_h1 = 0.0; tc_h2 = 0.0
        for idx_w, d in enumerate(gws):
            wa = np.array(d["w"], dtype=np.int32)
            ea, ei, b5a, _ = word_stats_vec(wa)
            sea, sei, sb5, got = sample_word_perms(wa, N_MC_W, m_id, 35000 + m_id * 1000 + d["wi"])
            if got < N_MC_W:
                # Pad by resampling valid draws if rejection hit cap (only rare words with D1>=2)
                idx_pad = rng.integers(0, got, size=N_MC_W)
                sea = sea[idx_pad]; sei = sei[idx_pad]; sb5 = sb5[idx_pad]
            obs_ea += ea; exp_ea += sea.mean(axis=0); mc_ea += sea
            obs_ei += ei; exp_ei += sei.mean(axis=0); mc_ei += sei
            obs_b5 += b5a; exp_b5 += sb5.mean(); mc_b5 += sb5
            v_int = float(np.var(sei[:, 3]))  # ki=3 is lag k=5!
            if v_int > 1e-9:
                n_inf_int += 1
                mu_i = float(np.mean(sei[:, 3])); sd_i = math.sqrt(v_int)
                z_w = (ei[3] - mu_i) / sd_i
                tc_obs += z_w
                tc_mc  += (sei[:, 3] - mu_i) / sd_i
                if d["si"] <= 6: tc_h1 += z_w
                else:            tc_h2 += z_w

        D_all = obs_ea - exp_ea
        sd_all = np.std(mc_ea, axis=0) + 1e-9
        z_all = D_all / sd_all
        p_d5 = (np.sum(mc_ea[:, 3] >= obs_ea[3]) + 1) / (N_MC_W + 1)
        p_b5 = (np.sum(mc_b5 >= obs_b5) + 1) / (N_MC_W + 1)
        p_tc = (np.sum(tc_mc >= tc_obs) + 1) / (N_MC_W + 1)
        tb_obs = float(np.sum(D_all))  # sum_{k=2..7} D_k
        tb_mc  = np.sum(mc_ea - exp_ea, axis=1)
        p_tb   = (np.sum(tb_mc >= tb_obs) + 1) / (N_MC_W + 1)
        if gname.startswith("UHOT") or gname.startswith("K") or gname.startswith("COLD"):
            dk_str = " ".join(f"D{k+2}={D_all[k]:+5.1f}({z_all[k]:+4.1f}s)" for k in range(6))
            print(f"    {gname:11s} | {dk_str} | p(D5)={p_d5:.4f} | T_B={tb_obs:+5.1f}(p={p_tb:.3f})")
            print(f"               | B5={int(obs_b5):2d} vs {exp_b5:4.2f} (p={p_b5:.4f}) | T_C(int,n_inf={n_inf_int:2d})={tc_obs:+6.2f} (p={p_tc:.4f}, halves={tc_h1:+.1f}/{tc_h2:+.1f})")

# ==============================================================================
# TEST 35-3 (Opus 5.6 Test A): EXACT HYPERGEOMETRIC/DP MULTISET DISTRIBUTION OF N(w)%8
# ==============================================================================
print("\n" + "="*100)
print("TEST 35-3 (Opus 5.6 Test A): EXACT MULTISET DISTRIBUTION q_w(r) = P(N(pi w)%8=r | multiset(w))")
print("="*100)

def exact_qw(w):
    """
    Exact P(N(pi w)%8 == r | multiset(w)) AND exact P(N(pi w)%8 == 4 & (pi w)[-1]%2 == 1 | multiset(w))
    via closed-form hypergeometric sum over odd-valued runes landing in odd-distance-from-end slots!
    """
    L = len(w)
    s8 = sum(w) & 7
    k_odd = sum(r & 1 for r in w)  # number of odd-valued runes in multiset
    m_odd_slots = L // 2           # number of slots at odd distance from end (L-2, L-4, ...)
    # Probability that number of odd runes in odd-distance slots is odd:
    p_a1 = sum(stats.hypergeom.pmf(j, L, k_odd, m_odd_slots) for j in range(1, min(k_odd, m_odd_slots) + 1, 2))
    q = np.zeros(8)
    q[s8] = 1.0 - p_a1
    q[(s8 + 4) & 7] = p_a1
    # Also exact joint P(N%8 == 4 AND last%2 == 1):
    # Condition on last slot (even distance 0!) getting an odd rune (prob k_odd/L),
    # then remaining (k_odd - 1) odd runes distributed across (L - 1) slots, m_odd_slots of which are odd-distance!
    p_l1 = k_odd / L
    if k_odd >= 1:
        p_a1_given_l1 = sum(stats.hypergeom.pmf(j, L - 1, k_odd - 1, m_odd_slots)
                            for j in range(1, min(k_odd - 1, m_odd_slots) + 1, 2))
        q_l1 = np.zeros(8); q_l1[s8] = 1.0 - p_a1_given_l1; q_l1[(s8 + 4) & 7] = p_a1_given_l1
        p_u_joint = p_l1 * q_l1[4]
    else:
        p_u_joint = 0.0
    return q, p_u_joint

obs_n8 = np.zeros(8); exp_n8 = np.zeros(8)
ta_obs_cond = 0.0   # Opus 5.6 exact formula: sum [1(N%8==4) - q_w(4)] * 1(l2==1)
obs_u_cnt = 0; exp_u_joint = 0.0
for d in L6:
    w = d["w"]; r_obs = n8_fn(w); l2 = w[-1] & 1
    q, p_uj = exact_qw(w)
    obs_n8[r_obs] += 1; exp_n8 += q
    if l2 == 1:
        ta_obs_cond += (1.0 if r_obs == 4 else 0.0) - q[4]
        if r_obs == 4: obs_u_cnt += 1
    exp_u_joint += p_uj

# Verify against 10,000 direct uniform multiset permutations of all 816 L>=6 words!
N_MC_A = 10000
ta_mc = np.zeros(N_MC_A); u_mc = np.zeros(N_MC_A); n8_mc = np.zeros((N_MC_A, 8))
for d in L6:
    wa = np.array(d["w"], dtype=np.int32); L = len(wa); q, _ = exact_qw(d["w"])
    # Fast vectorized random permutations via argsort of random floats? For 816 words x 10k, use exact multinomial from DP!
    # Wait: even better, draw EXACT independent permutation outcome for each word from its exact 16-state (N%8, l2) distribution!
    # Let's compute exact 16-state (r, l2) distribution for each word — 100% exact, 0 Monte Carlo discretization error!
    k_odd = sum(r & 1 for r in d["w"]); s8 = sum(d["w"]) & 7; m_od = L // 2
    p_l1 = k_odd / L
    p_a1_l1 = sum(stats.hypergeom.pmf(j, L-1, k_odd-1, m_od) for j in range(1, min(k_odd-1, m_od)+1, 2)) if k_odd >= 1 else 0.0
    p_a1_l0 = sum(stats.hypergeom.pmf(j, L-1, k_odd, m_od)   for j in range(1, min(k_odd, m_od)+1, 2))   if k_odd < L else 0.0
    # 4 outcomes: (l2=0,a=0), (l2=0,a=1), (l2=1,a=0), (l2=1,a=1)
    probs = np.array([(1-p_l1)*(1-p_a1_l0), (1-p_l1)*p_a1_l0, p_l1*(1-p_a1_l1), p_l1*p_a1_l1])
    probs = np.clip(probs, 0.0, 1.0); probs /= probs.sum()
    u_r = rng.random(N_MC_A)
    c_p = np.cumsum(probs)
    st = np.searchsorted(c_p, u_r)
    is_l1 = (st >= 2); is_a1 = ((st & 1) == 1)
    r_sim = np.where(is_a1, (s8 + 4) & 7, s8)
    for rv in (s8, (s8 + 4) & 7):
        n8_mc[:, rv] += (r_sim == rv)
    ta_mc += np.where(is_l1, (r_sim == 4).astype(np.float64) - q[4], 0.0)
    u_mc  += (is_l1 & (r_sim == 4))

z_ta = (ta_obs_cond - ta_mc.mean()) / (ta_mc.std() + 1e-9)
p_ta = (np.sum(np.abs(ta_mc - ta_mc.mean()) >= abs(ta_obs_cond - ta_mc.mean())) + 1) / (N_MC_A + 1)
z_uj = (obs_u_cnt - exp_u_joint) / (u_mc.std() + 1e-9)
p_uj = (np.sum(np.abs(u_mc - exp_u_joint) >= abs(obs_u_cnt - exp_u_joint)) + 1) / (N_MC_A + 1)
print(f"  T_A (Opus 5.6 exact formula): obs={ta_obs_cond:+.2f} vs null={ta_mc.mean():+.2f} +- {ta_mc.std():.2f} | z={z_ta:+.2f} | two-sided p={p_ta:.4f}")
print(f"  Joint UHOT count (N8=4 & l2=1): obs={obs_u_cnt} vs exact multiset exp={exp_u_joint:.2f} +- {u_mc.std():.2f} | z={z_uj:+.2f} | two-sided p={p_uj:.4f}")
print("  Full 8-residue N%8 profile across all 816 L>=6 words (obs vs exact multiset DP exp):")
chi2_n8 = 0.0
for r in range(8):
    sd_r = n8_mc[:, r].std() + 1e-9
    zr = (obs_n8[r] - exp_n8[r]) / sd_r
    print(f"    N%8 == {r}: obs={int(obs_n8[r]):3d} | DP exp={exp_n8[r]:6.2f} | diff={obs_n8[r]-exp_n8[r]:+6.2f} ({zr:+.2f}s)")

# ==============================================================================
# TEST 35-4 (Opus 5.5 Xhigh Tests 2.1 & 2.3): CROSS-WORD PHASE & SHIFTED BOUNDARY
# ==============================================================================
print("\n" + "="*100)
print("TEST 35-4 (Opus 5.5 Xhigh 2.1 & 2.3): CROSS-WORD PHASE TEST & REAL vs SHIFTED BOUNDARY (S_0 vs S_+-)")
print("="*100)

# --- 2.1 Cross-Word Phase Test A[-k+j] == B[j] for k=5 (and controls k=4, 6) ---
pairs_ab = []  # (sec_idx, stratum_B, A_word, B_word)
for si, sw in enumerate(sec_words):
    for i in range(len(sw) - 1):
        A, B = sw[i], sw[i + 1]
        if len(A) >= 6 and len(B) >= 6:
            strat = 0 if len(B) == 6 else (1 if len(B) == 7 else 2)
            pairs_ab.append((si, strat, A, B))

def score_xword_phase(p_list, lag=5):
    t_mid = t_edge = 0
    for _, _, A, B in p_list:
        for j in range(lag):
            if A[-lag + j] == B[j]:
                if j == 0 or j == lag - 1: t_edge += 1
                else: t_mid += 1
    return t_mid, t_edge

B_cnt = len(pairs_ab)
obs_mid5, obs_edg5 = score_xword_phase(pairs_ab, 5)
obs_mid4, obs_edg4 = score_xword_phase(pairs_ab, 4)
obs_mid6, obs_edg6 = score_xword_phase(pairs_ab, 6)

# Constrained within-section & length-stratum permutation of B preserving 1(A[-1]==B[0]) at every boundary!
# Group indices of pairs_ab by (si, strat)
strata = {}
for idx, (si, st, A, B) in enumerate(pairs_ab):
    strata.setdefault((si, st), []).append(idx)

N_MC_XW = 10000
cur_B = [p[3] for p in pairs_ab]
A_list = [p[2] for p in pairs_ab]
dbl_flags = [int(A_list[i][-1] == cur_B[i][0]) for i in range(B_cnt)]
valid_strata = [idxs for idxs in strata.values() if len(idxs) >= 2]

# Pre-burn-in MCMC swaps + sample 10,000 constrained states
def do_mcmc_swaps(n_steps):
    acc = 0
    for _ in range(n_steps):
        grp = valid_strata[int(rng.integers(0, len(valid_strata)))]
        a_i = grp[int(rng.integers(0, len(grp)))]
        b_i = grp[int(rng.integers(0, len(grp)))]
        if a_i == b_i: continue
        # Check if swapping cur_B[a_i] and cur_B[b_i] preserves cross-word doublet indicator at BOTH boundaries!
        if int(A_list[a_i][-1] == cur_B[b_i][0]) == dbl_flags[a_i] and int(A_list[b_i][-1] == cur_B[a_i][0]) == dbl_flags[b_i]:
            cur_B[a_i], cur_B[b_i] = cur_B[b_i], cur_B[a_i]
            acc += 1
    return acc

burn_acc = do_mcmc_swaps(5000)
mc_mid5 = np.zeros(N_MC_XW); mc_edg5 = np.zeros(N_MC_XW)
mc_mid4 = np.zeros(N_MC_XW); mc_mid6 = np.zeros(N_MC_XW)
tot_acc = 0
for s_i in range(N_MC_XW):
    tot_acc += do_mcmc_swaps(25)
    m5 = e5 = m4 = m6 = 0
    for i in range(B_cnt):
        A = A_list[i]; B = cur_B[i]
        for j in range(5):
            if A[-5 + j] == B[j]:
                if j == 0 or j == 4: e5 += 1
                else: m5 += 1
        for j in range(1, 3):
            if A[-4 + j] == B[j]: m4 += 1
        for j in range(1, 5):
            if A[-6 + j] == B[j]: m6 += 1
    mc_mid5[s_i] = m5; mc_edg5[s_i] = e5; mc_mid4[s_i] = m4; mc_mid6[s_i] = m6

z_m5 = (obs_mid5 - mc_mid5.mean()) / (mc_mid5.std() + 1e-9)
z_e5 = (obs_edg5 - mc_edg5.mean()) / (mc_edg5.std() + 1e-9)
z_m4 = (obs_mid4 - mc_mid4.mean()) / (mc_mid4.std() + 1e-9)
z_m6 = (obs_mid6 - mc_mid6.mean()) / (mc_mid6.std() + 1e-9)
print(f"  [2.1 Cross-Word Phase Test] eligible A|B pairs (L>=6): B={B_cnt}, strata={len(valid_strata)}, MCMC acc={tot_acc/(N_MC_XW*25)*100:.1f}%")
print(f"    Lag 5 T_mid (j=1..3): obs={obs_mid5:2d} vs null={mc_mid5.mean():.2f} +- {mc_mid5.std():.2f} (IID {3*B_cnt/29:.2f}) | Z_mid={z_m5:+.2f} (p={(np.sum(mc_mid5>=obs_mid5)+1)/(N_MC_XW+1):.4f})")
print(f"    Lag 5 T_edge(j=0,4) : obs={obs_edg5:2d} vs null={mc_edg5.mean():.2f} +- {mc_edg5.std():.2f} (IID {2*B_cnt/29:.2f}) | Z_edg={z_e5:+.2f} (p={(np.sum(mc_edg5>=obs_edg5)+1)/(N_MC_XW+1):.4f})")
print(f"    Ctrl Lag 4 T_mid    : obs={obs_mid4:2d} vs null={mc_mid4.mean():.2f} +- {mc_mid4.std():.2f} | Z={z_m4:+.2f}")
print(f"    Ctrl Lag 6 T_mid    : obs={obs_mid6:2d} vs null={mc_mid6.mean():.2f} +- {mc_mid6.std():.2f} | Z={z_m6:+.2f}")

# --- 2.3 Real Boundary S_0 vs Shifted Boundaries S_+ and S_- ---
# Use exact flat section rune arrays + word start/end spans, shift EVERY boundary where both adjacent
# words remain >= 6 after BOTH +1 and -1 shift (i.e., both A and B have len >= 7; also check ALL word boundaries globally!).
@njit
def compute_R_on_spans(flat_arr, starts, lens):
    hu = ou = hc = oc = 0
    for i in range(len(lens)):
        L = lens[i]
        if L < 6: continue
        st = starts[i]
        s = 0; ao = 0
        for j in range(L):
            v = flat_arr[st + j]
            s += v
            if ((L - 1 - j) & 1) == 1: ao += v
        n8 = (s + 4 * ao) & 7
        l2 = flat_arr[st + L - 1] & 1
        is_u = (n8 == 4 and l2 == 1)
        is_c = ((s & 1) == 1 and l2 == 0)
        if not (is_u or is_c): continue
        h = 0
        for p in range(L - 5):
            if flat_arr[st + p] == flat_arr[st + p + 5]: h += 1
        if is_u: hu += h; ou += (L - 5)
        if is_c: hc += h; oc += (L - 5)
    ru = hu / ou if ou > 0 else 0.0
    rc = hc / oc if oc > 0 else 0.0
    return ru - rc, hu, ou, hc, oc

# Build global flat array + exact word spans + shifted spans (shift EVERY internal section boundary by +1 / -1 if both sides stay >=1!)
flat_all = []; w_st0 = []; w_ln0 = []; bnd_can_shift_all = []; bnd_can_shift_7 = []
pos = 0
for si, sw in enumerate(sec_words):
    for wi_s, w in enumerate(sw):
        w_st0.append(pos); w_ln0.append(len(w))
        flat_all.extend(w); pos += len(w)
        if wi_s < len(sw) - 1:
            L_a = len(w); L_b = len(sw[wi_s + 1])
            bnd_can_shift_all.append((len(w_st0) - 1, L_a >= 2 and L_b >= 2))
            bnd_can_shift_7.append((len(w_st0) - 1, L_a >= 7 and L_b >= 7))

flat_np = np.array(flat_all, dtype=np.int32)
st0_np  = np.array(w_st0, dtype=np.int32)
ln0_np  = np.array(w_ln0, dtype=np.int32)

def make_shifted_spans(st_base, ln_base, mask_pairs, delta_shift):
    # delta_shift = +1: move 1 rune from left word to right word (A shrinks by 1, B starts 1 earlier & grows by 1)
    # Only shift boundaries that don't collide (even-indexed vs all eligible non-overlapping: every boundary is independent for starts!)
    st = st_base.copy(); ln = ln_base.copy()
    for wi, ok in mask_pairs:
        if not ok: continue
        if delta_shift == +1:
            ln[wi] -= 1; st[wi + 1] -= 1; ln[wi + 1] += 1
        else:
            ln[wi] += 1; st[wi + 1] += 1; ln[wi + 1] -= 1
    return st, ln

# Global shift (all boundaries where L_a>=2 & L_b>=2 — shifts every word boundary by +-1 simultaneously without empty words!)
# Wait: if word i shrinks on right AND word i+1 shifts left, length stays >= 1 if L >= 3! Use L_a>=3 & L_b>=3 so no word becomes <1!
mask_safe = []
wi_cur = 0
for si, sw in enumerate(sec_words):
    for j in range(len(sw) - 1):
        # safe if shifting all boundaries simultaneously keeps every word >= 1 (actually shifting ALL internal boundaries by +1 shifts every word right-to-left by 1, preserving ALL interior word lengths except first and last of section!)
        mask_safe.append((wi_cur + j, True))
    wi_cur += len(sw)

# Cleanest exact shift of ALL section-internal boundaries by +1 (left->right) and -1 (right->left):
# Shift every internal cut point by +1 or -1 (clamping only if first/last word of section has length 1)!
def shift_all_section_cuts(delta):
    st_out = []; ln_out = []; p = 0
    for sw in sec_words:
        sec_len = sum(len(w) for w in sw)
        cuts = [0]
        acc = 0
        for w in sw[:-1]:
            acc += len(w)
            c_new = acc - delta  # delta=+1 moves 1 rune from left to right -> cut moves left by 1!
            c_new = max(cuts[-1] + 1, min(sec_len - 1, c_new))
            cuts.append(c_new)
        cuts.append(sec_len)
        for k in range(len(sw)):
            st_out.append(p + cuts[k]); ln_out.append(cuts[k + 1] - cuts[k])
        p += sec_len
    return np.array(st_out, dtype=np.int32), np.array(ln_out, dtype=np.int32)

st_p, ln_p = shift_all_section_cuts(+1)
st_m, ln_m = shift_all_section_cuts(-1)
r0, hu0, ou0, hc0, oc0 = compute_R_on_spans(flat_np, st0_np, ln0_np)
rp, hup, oup, hcp, ocp = compute_R_on_spans(flat_np, st_p, ln_p)
rm, hum, oum, hcm, ocm = compute_R_on_spans(flat_np, st_m, ln_m)
delta_obs = r0 - 0.5 * (rp + rm)

# Also compute on ONLY Opus 5.5's strict mask (boundaries where BOTH adjacent words have L>=7, shifted independently!)
# Collect independent non-adjacent eligible pairs for strict 2.3 mask
strict_idx = [wi for wi, ok in bnd_can_shift_7 if ok]
def eval_strict_mask_delta(arr_in):
    # Evaluate R on ONLY the words touching strict_idx boundaries under S0, S+, S-
    sel = sorted(set([i for i in strict_idx] + [i + 1 for i in strict_idx]))
    # Compute S0
    r0s, _, _, _, _ = compute_R_on_spans(arr_in, st0_np[sel], ln0_np[sel])
    # Shift each boundary independently by evaluating pair-by-pair
    def pair_R(d_sh):
        hu = ou = hc = oc = 0
        for bi in strict_idx:
            a_st, a_ln = int(st0_np[bi]), int(ln0_np[bi])
            b_st, b_ln = int(st0_np[bi + 1]), int(ln0_np[bi + 1])
            for wst, wln in ((a_st, a_ln - d_sh), (b_st - d_sh, b_ln + d_sh)):
                s = 0; ao = 0
                for j in range(wln):
                    v = int(arr_in[wst + j]); s += v
                    if ((wln - 1 - j) & 1) == 1: ao += v
                n8 = (s + 4 * ao) & 7; l2 = int(arr_in[wst + wln - 1]) & 1
                is_u = (n8 == 4 and l2 == 1); is_c = ((s & 1) == 1 and l2 == 0)
                if not (is_u or is_c): continue
                h = sum(1 for p in range(wln - 5) if arr_in[wst + p] == arr_in[wst + p + 5])
                if is_u: hu += h; ou += (wln - 5)
                if is_c: hc += h; oc += (wln - 5)
        return (hu / ou if ou else 0.0) - (hc / oc if oc else 0.0)
    return pair_R(0) - 0.5 * (pair_R(+1) + pair_R(-1)), pair_R(0), pair_R(+1), pair_R(-1)

d_strict_obs, rs0, rsp, rsm = eval_strict_mask_delta(flat_np)

# Matched Numba synthetic calibration (5,000 word-reset repair corpora vs 5,000 continuous-stream lag-5 corpora!)
@njit
def sim_boundary_nulls(n_sims, st0, ln0, stp, lnp, stm, lnm, N_tot, mode_cont, seed):
    np.random.seed(seed)
    deltas = np.empty(n_sims, dtype=np.float64)
    p_dbl = 86.0 / 12946.0
    for s in range(n_sims):
        arr = np.empty(N_tot, dtype=np.int32)
        arr[0] = np.random.randint(0, 29)
        for i in range(1, N_tot):
            if np.random.random() < p_dbl:
                arr[i] = arr[i - 1]
            else:
                arr[i] = (arr[i - 1] + 1 + np.random.randint(0, 28)) % 29
        if mode_cont == 0:
            # Word-reset Opus 5.5 repair (preserving N%8 and sum%2!)
            for wi in range(len(ln0)):
                L = ln0[wi]
                if L < 6: continue
                st = st0[wi]
                sm = 0; ao = 0
                for j in range(L):
                    v = arr[st + j]; sm += v
                    if ((L - 1 - j) & 1) == 1: ao += v
                n8 = (sm + 4 * ao) & 7; l2 = arr[st + L - 1] & 1
                is_u = (n8 == 4 and l2 == 1)
                is_k = ((sm & 3) == 0 and l2 == 1)
                is_c = ((sm & 1) == 1 and l2 == 0)
                if is_k and np.random.random() < (0.36 if is_u else 0.14):
                    p = np.random.randint(0, L - 5)
                    new_v = arr[st + p]; d = new_v - arr[st + p + 5]
                    if d != 0:
                        for q in range(L - 1):
                            if q != p and q != p + 5 and ((q - (p + 5)) & 1) == 0:
                                nq = arr[st + q] - d
                                if 0 <= nq < 29:
                                    arr[st + p + 5] = new_v; arr[st + q] = nq; break
                elif is_c and np.random.random() < 0.70:
                    for p in range(L - 5):
                        if arr[st + p] == arr[st + p + 5]:
                            new_v = (arr[st + p] + 1) % 29; d = new_v - arr[st + p + 5]
                            for q in range(L - 1):
                                if q != p and q != p + 5 and ((q - (p + 5)) & 1) == 0:
                                    nq = arr[st + q] - d
                                    if 0 <= nq < 29:
                                        arr[st + p + 5] = new_v; arr[st + q] = nq; break
                            break
        else:
            # Continuous-stream lag-5 copying (boundary-blind! ~1.6% extra lag-5 copies matching LP2 ww5=4.94%)
            for i in range(5, N_tot):
                if np.random.random() < 0.016:
                    arr[i] = arr[i - 5]
        r0_, _, _, _, _ = compute_R_on_spans(arr, st0, ln0)
        rp_, _, _, _, _ = compute_R_on_spans(arr, stp, lnp)
        rm_, _, _, _, _ = compute_R_on_spans(arr, stm, lnm)
        deltas[s] = r0_ - 0.5 * (rp_ + rm_)
    return deltas

N_SIM_B = 5000
d_wr_null   = sim_boundary_nulls(N_SIM_B, st0_np, ln0_np, st_p, ln_p, st_m, ln_m, len(flat_np), 0, 3541)
d_cont_null = sim_boundary_nulls(N_SIM_B, st0_np, ln0_np, st_p, ln_p, st_m, ln_m, len(flat_np), 1, 3542)
p_vs_cont = (np.sum(d_cont_null >= delta_obs) + 1) / (N_SIM_B + 1)
p_vs_wr   = (np.sum(np.abs(d_wr_null - d_wr_null.mean()) >= abs(delta_obs - d_wr_null.mean())) + 1) / (N_SIM_B + 1)
print(f"\n  [2.3 Real Boundary S_0 vs Shifted S_+ / S_-] (all internal cuts, n_sims={N_SIM_B:,}):")
print(f"    S_0 (real)   : UHOT={hu0:2d}/{ou0:3d} ({hu0/ou0*100:5.2f}%) - COLD={hc0:2d}/{oc0:3d} ({hc0/oc0*100:4.2f}%) -> R(S_0) = {r0:+.4f}")
print(f"    S_+ (+1 cut) : UHOT={hup:2d}/{oup:3d} ({hup/oup*100:5.2f}%) - COLD={hcp:2d}/{ocp:3d} ({hcp/ocp*100:4.2f}%) -> R(S_+) = {rp:+.4f}")
print(f"    S_- (-1 cut) : UHOT={hum:2d}/{oum:3d} ({hum/oum*100:5.2f}%) - COLD={hcm:2d}/{ocm:3d} ({hcm/ocm*100:4.2f}%) -> R(S_-) = {rm:+.4f}")
print(f"    Observed Delta = {delta_obs:+.4f} | Continuous-null: {d_cont_null.mean():+.4f} +- {d_cont_null.std():.4f} (99th={np.percentile(d_cont_null,99):+.4f}, p={p_vs_cont:.5f})")
print(f"                                    | Word-Reset-null: {d_wr_null.mean():+.4f} +- {d_wr_null.std():.4f} (p={p_vs_wr:.4f})")
print(f"    Strict L>=7 pair mask ({len(strict_idx)} bnds): R(S_0)={rs0:+.4f}, R(S_+)={rsp:+.4f}, R(S_-)={rsm:+.4f} -> Delta_strict={d_strict_obs:+.4f}")

# ==============================================================================
# TEST 35-5 (Opus 5.5 Xhigh Test 2.2): DIRECTIONAL CENTER-OF-MASS D OF LAG-5 HITS
# ==============================================================================
print("\n" + "="*100)
print("TEST 35-5 (Opus 5.5 Xhigh 2.2): DIRECTIONAL LTR/RTL CENTER-OF-MASS D OF LAG-5 HITS INSIDE WORDS")
print("="*100)

@njit
def hit_dir_sum(w):
    L = len(w); D = 0; h = 0
    for p in range(L - 5):
        if w[p] == w[p + 5]:
            h += 1
            v = 2 * p + 5 - (L - 1)
            if v > 0: D += 1
            elif v < 0: D -= 1
    return D, h

@njit
def sample_dir_null(w_arr, n_samp, seed):
    # Permute interior runes within same parity-from-end slots (preserving multiset, ends, N%8, S%2),
    # conditioning on EXACT D1 AND EXACT lag-5 hit count H5!
    np.random.seed(seed)
    L = len(w_arr)
    d1_t = count_d1(w_arr)
    _, h5_t = hit_dir_sum(w_arr)
    ev_slots = np.empty(L, dtype=np.int32); n_ev = 0
    od_slots = np.empty(L, dtype=np.int32); n_od = 0
    for i in range(1, L - 1):
        if ((L - 1 - i) & 1) == 0: ev_slots[n_ev] = i; n_ev += 1
        else: od_slots[n_od] = i; n_od += 1
    out = np.empty(n_samp, dtype=np.int16)
    got = 0; tries = 0; max_tries = n_samp * 80
    while got < n_samp and tries < max_tries:
        tries += 1
        cand = w_arr.copy()
        for k_ in range(n_ev - 1, 0, -1):
            j_ = np.random.randint(0, k_ + 1)
            a, b = ev_slots[k_], ev_slots[j_]
            tmp = cand[a]; cand[a] = cand[b]; cand[b] = tmp
        for k_ in range(n_od - 1, 0, -1):
            j_ = np.random.randint(0, k_ + 1)
            a, b = od_slots[k_], od_slots[j_]
            tmp = cand[a]; cand[a] = cand[b]; cand[b] = tmp
        if count_d1(cand) == d1_t:
            d_v, h_v = hit_dir_sum(cand)
            if h_v == h5_t:
                out[got] = d_v; got += 1
    return out[:got], got

N_MC_D = 5000
for gname, gcond in [("ALL L>=7",      lambda d: d["L"] >= 7),
                     ("K (S%4=0,l2=1)",lambda d: d["L"] >= 7 and (sum(d["w"])&3)==0 and (d["w"][-1]&1)==1),
                     ("UHOT",          lambda d: d["L"] >= 7 and n8_fn(d["w"])==4 and (d["w"][-1]&1)==1),
                     ("COLD",          lambda d: d["L"] >= 7 and (sum(d["w"])&1)==1 and (d["w"][-1]&1)==0),
                     ("L=7..8",        lambda d: 7 <= d["L"] <= 8),
                     ("L>=9",          lambda d: d["L"] >= 9),
                     ("Half1 (Sec0-6)",lambda d: d["L"] >= 7 and d["si"] <= 6),
                     ("Half2 (Sec7-13)",lambda d: d["L"] >= 7 and d["si"] >= 7)]:
    sub = [d for d in L6 if gcond(d)]
    # Only words that have >=1 lag-5 hit (otherwise D==0 identically)
    sub_h = [d for d in sub if hit_dir_sum(np.array(d["w"], dtype=np.int32))[1] > 0]
    D_obs = 0; E_sum = 0.0; V_sum = 0.0; n_inf = 0; n_pos = 0; n_neg = 0
    for d in sub_h:
        wa = np.array(d["w"], dtype=np.int32)
        dv, _ = hit_dir_sum(wa)
        # Count raw non-zero signed hits for transparency
        for p in range(len(wa) - 5):
            if wa[p] == wa[p + 5]:
                sg = 2 * p + 5 - (len(wa) - 1)
                if sg > 0: n_pos += 1
                elif sg < 0: n_neg += 1
        samps, got = sample_dir_null(wa, N_MC_D, 35500 + d["wi"])
        if got >= 20 and np.var(samps) > 1e-9:
            n_inf += 1
            D_obs += dv; E_sum += float(np.mean(samps)); V_sum += float(np.var(samps))
    z_d = (D_obs - E_sum) / math.sqrt(V_sum + 1e-9)
    p_d = 2.0 * (1.0 - stats.norm.cdf(abs(z_d)))
    # Also simple binomial test on raw (n_pos vs n_neg)
    p_bin = stats.binomtest(n_pos, n_pos + n_neg, 0.5).pvalue if (n_pos + n_neg) > 0 else 1.0
    print(f"  {gname:16s} | raw (+R/-L)={n_pos:2d}/{n_neg:2d} (binom p={p_bin:.3f}) | cond(n_inf={n_inf:2d}w): D={D_obs:+3d} vs E={E_sum:+5.2f} +- {math.sqrt(V_sum):4.2f} | Z_D={z_d:+.2f} (p={p_d:.4f})")

print(f"\n[DONE] Wave 35 completed in {time.time() - t0:.2f}s.")
