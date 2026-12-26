# Multi-Model Peer Verification & Round-5 Closing Consensus (Waves 35–39)

To eliminate single-model blind spots and enforce strict pre-registration, Waves 35–39 were designed and audited across an independent multi-model panel (**Gemini** executing/engineering all calibrated Python/Numba suites, **Claude Opus 5.6**, **GPT-6.3 Astra**, **Claude Sonnet 5.5 High**, and **GLM-5.4**).

Every hypothesis proposed by any model was required to pass:
1. **Mandatory synthetic positive controls** (with 19% unknown bypass + 2% Layer-2 noise) before trusting any negative result on LP2.
2. **Conservative permutation p-values** `p_MC = (1 + k) / (1 + N)` with fixed random seeds and raw numerator/denominator counters.
3. **Out-of-sample cross-validation** (`14-fold` grouped by section + word-cluster bootstrap) and **two-half replication** (`H1: Sec 0..6` vs `H2: Sec 7..13`).
4. **Explicit separation** between pre-registered confirmations and `post-hoc` exploratory findings.

---

## Summary of Pre-Registered Closing Waves (`W35–W39`)

| Wave | Proposed By | Core Test & Positive Controls | Result on Live LP2 |
|---|---|---|---|
| **W35** | Opus 5.6, Opus 5.5 Xhigh, GPT-6.3 | `S_8 vs A_odd` CV; `Mode A/B/C` multiset spectrum; Exact DP `N%8`; cross-word phase & `±1` boundary shift; LTR/RTL symmetry | Word boundaries strictly causal (`p = 0.00020`); residual lag-5 & bigram echoes survive `Mode C`; zero cross-word sync (`p = 0.60`); zero LTR/RTL drift (`p = 0.68`); `A_odd` adds no CV gain over `S_8`. |
| **W36** | Opus 5.6 & GPT-6.3 (unanimous) | `COLD D4↑/D5↓` (`20k` Mode C); Alphabet-invariant `IoC_600` scan of `S(P)+28-Ring` (`117.15M` align, `2/2` random-`S` controls `PASS`) | `COLD` mirror borderline (`INT p = 0.00835`, H2-heavy); `S(P) + 28-Ring + (Primes / 22 Canon Books / LP1)` **CLOSED** (`0` hits). |
| **W37** | Claude Arena, Opus 5.6, GPT-6.3 | `V37-A` pair-independent `S*`; `V37-C` 4-split word holdout; `W37-L1` `-1`-masked `Diff-IoC` (`P<=512`, `7/7` controls `PASS`); `W37-L2` Joint Mode-C Holm/max-Z & mirror involutions | `COLD* = 0.88% (p = 0.00010)` pair-independent; `W37-L1` **0/30** `<0.01` (**CLOSED**); `COLD` mirror fails Holm `<0.01` (`p_maxZ = 0.0479`); fixed mirror involutions **CLOSED**; `T_B(UHOT)` (`p_maxZ = 0.0016`) & `J_OTHER` (`p_Holm = 0.0085`) survive. |
| **W38** | GLM-5.4 follow-up | Arbitrary per-period `Quagmire` (`3/3` controls `PASS`); `w[-1]%8==5` & `O`-parity CV; `S(P)`-invariant affine lag-`k` autokey (`2/2` controls `PASS`) | Arbitrary `Quagmire` (`cont P<=120`, `word<=12`, `line<=30`) & `S(P)+a·C[p-k]` **CLOSED**; `w[-1]%8==5` multi-rune (`C,P,NG`) & strictly `k=5` (`p = 0.00130`, *post-hoc*); `O`-parity fails vs `S%2`. |
| **W39** | Opus 5.6 & GPT-6.3 (Round 4) | `W39-A1` `H=[S%4==0 & l%8==5]` `10k S_29` relabeling `max-16`; `W39-A2` CV transportability (`S_29 / mod2 / mod4 / mod8`); `W39-B` `M_alg` vs `M_pos / M_filt` (`5/5` controls `PASS`) | Narrow `H` **FAILS** `max-16` (`p_max = 0.56644`; `C(5)` is `0/4` in `S%4==0`); `GP 0..28` beats `S_29` (`p = 0.00067`, `~83%` from `mod 2`); **`M_alg` beats ALL positional models** on `ALL / INT / STRICT INT` & `H1 / H2` (`Mode-C p = 0.5027`). |

---

## Verbatim Round-5 Closing Sign-Offs

### GPT-6.3 Astra (Round 5)
> - Confirmed: Layer 1 is not decrypted; tested key classes, periodic/autokey schemes, and hundreds of reversible architectures are closed within stated bounds.
> - This is a practical search boundary, not a proof of impossibility for every cipher.
> - For Layer 2, whole-word GP arithmetic predicts better than positional models across all slices and both halves.
> - The advantage is driven mainly by parity (`mod 2`); the narrow condition `S%4==0 & last%8==5` failed the global threshold.
> - The data support a numeric structure in Layer 2, but do not identify a specific algorithm or causal mechanism.
> - Without a new external key or artifact, further broad searches should not be run; freeze the current boundary and uncertainty.

### Claude Opus 5.6 (Round 5)
> - Layer 1: practically closed for all tested classes and ranges; halt general search without a new key/artifact.
> - This is an operational attack boundary, not a proof of absolute cryptographic indistinguishability.
> - Layer 2: a reproducible within-word algebraic signal is confirmed; `M_alg` outperforms positional models across all slices and both halves.
> - However, the narrow rule `S%4==0 & w[-1]%8==5` does not survive global correction — do not fix it as the mechanism.
> - Most predictive power comes from parity, and the exact generating code remains unidentified.
> - Without an external key, artifact, or new independent prediction, further sweeps are not justified.
