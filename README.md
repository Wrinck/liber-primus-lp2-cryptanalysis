# Cicada 3301 — *Liber Primus* (LP2) Cryptanalysis & Statistical Forensics (Waves 1–39)

> **Русская версия:** [README.ru.md](README.ru.md) · **Full Technical Log (Waves 1–39):** [HANDOFF.md](HANDOFF.md) · **Errata & Visual/Artifact Findings:** [docs/ERRATA.md](docs/ERRATA.md) · **Multi-Model Closing Consensus:** [docs/CONSENSUS_ROUND5.md](docs/CONSENSUS_ROUND5.md)

A reproducible, calibration-gated cryptanalytic and forensic audit of the unsolved portion of Cicada 3301's **Liber Primus** (**LP2**, pages `17.jpg`–`72.jpg`, 14 sections, `12,947` runes, `2,893` errata-clean words) spanning **39 experimental waves**, **29 initial tracks**, and **>15.6 billion evaluated alignments/hypotheses** — with mandatory positive controls, out-of-sample cross-validation, and independent cross-verification across multiple frontier AI models.

---

## Executive Summary (Round-5 Closing Verdict)

### 1. Layer 1 (Continuous Stream & Anti-Doublet Layer) — Operational Boundary Reached
- **Confirmed baseline:** Unigram `IoC = 0.03448` (uniform `1/29`), flat `29×29` off-diagonal matrix (`od_z = +0.79`), and homogeneous **~81% adjacent-doublet suppression** (`86 / 12,933 = 0.665%`, `z = -17.35`) crossing word and line boundaries.
- **Cryptographic Indistinguishability (`Wave 33`):** Across 5 independent axes (`lag 2..100`, lossless compression `zlib-9` / `bz2-9` / `lzma`, full 6,473-bin `FFT` on `C / C%2 / C%4`, nonlinear mutual information `k=1..10`, and cross-word MI), Layer 1 is **statistically indistinguishable from an `AD-81%` random stream** (`p = 0.21..0.85`).
- **Closed families (all with passing positive controls, even under 19% unknown bypass + 2% Layer-2 edits):**
  - Classical polyalphabetic (`Vigenère` `L <= 6,500`, `Autokey`, `Beaufort`, `Variant Beaufort`, `Quagmire I–IV`, arbitrary per-period `Quagmire` `C_i = S_{i mod P}(P_i)` up to `cont P<=120`, `word P<=12`, `line P<=30`, `W38-A`).
  - `549M` 28-ring running-key alignments across 66 cached books + solved LP1 (`W29B`), plus `117.15M` alphabet-invariant `IoC_600` scans of `S(P) + 28-Ring + (Primes / φ(p) / 22 Canon Books / LP1)` (`W36-T2`).
  - Phase-preserving `-1`-masked variance-normalized `Diff-IoC` after 28-ring (`P = 2..512`, `lag = 1..200`, `k = 1..16`, `7/7` controls `PASS`, `0/30` LP2 tests `< 0.01`, `W37-L1`).
  - `S(P)`-invariant affine lag-`k` ciphertext autokey `C[p] = S(P[p]) + a·C[p-k] mod 29` (`cont k<=12`, `word k<=10`, `a=1..28`, `W38-C`).
  - `616` distinct reversible cipher architectures across 12 super-families (`W32`), `2²⁹` arbitrary multi-rune beam-search interrupters (`W23B`), `GF(29)` nonlinear S-boxes & 5-stage FSRs (`W19C`, `W27`), whole-word `BigInt mod 29^L` ciphers (`W24B`), 2014 PRNGs/OpenSSL/GnuPG/Base-60 streams (`W8–W21`).
- **Honest scientific boundary:** This establishes an **operational boundary** across all tested families and parameter ranges — *not* a mathematical impossibility proof. Broad blind searches without a new external key or artifact are no longer justified.

### 2. Layer 2 (Whole-Word Raw `0..28` Lag-5 Algebraic Structure) — Reproducible & Orthogonal to Layer 1
- **100% Orthogonal to Layer 1 (`W29A`):** Across 5 coupling axes (section/500r spatial correlation, local proximity, 3-regime doublet stratification, 18 neighbor contexts, and doublet word-class membership), the `86` doublets and `104` within-word lag-5 hits are statistically independent (`p = 0.14..1.00`).
- **Strictly Word-Boundary Locked (`W35-T4`):** Shifting word boundaries by `±1` rune completely destroys both `UHOT` and `COLD` (`Δ = +0.2040`, `0/5,000` continuous-null draws, `p = 0.00020`). Zero cross-word lag-5 sync (`Z = -0.14`, `p = 0.596`).
- **Verified Zero Artifact (`W23A`, `W23C`):** Reproduces identically (`99.992%` rune agreement) on independent `rtkd/iddqd` and 2014 `cijhho` transcriptions; absent on solved LP1/LP2 encrypted pages (`χ² = 1.26`) and plain English; survives global `1,000`-corpus look-elsewhere calibration (`0/1,000`, `2×` above MC max); zero layout/typesetting/ink/glyph-geometry confounding across all `56/56` LP2 pages (`2,831` aligned glyphs).
- **Wave 37–39 Discriminating Conclusions:**
  - **Pair-rune independence (`W37-A`):** Using $S^* = S - w[p] - w[p+5]$, `COLD*` (`S*%2==1 & last%2==0`) survives completely independently (`INT 3/339 = 0.88%, p = 0.00010`; `ALL 6/536 = 1.12%`). Meanwhile `S%4==0` acts on the **whole word** (splitting `S*%4=0` and `S*%4=2` via $S = S^* + 2w[p]$).
  - **Whole-word arithmetic beats positional post-processing (`W39-B`):** On 14-fold grouped-section CV log-loss with word-cluster bootstrap (`B = 2,000`), `M_alg` beats every positional/filter model (`M_pos_clean`, `M_pos_full`, `M_filt_int`) across **all 3 scopes (`ALL / INT / STRICT INT`)** and **both halves (`H1` & `H2`)**, while `M_pos_only` performs worse than the length-only baseline (`Mode-C` positional check `p==0 vs p>=1`: `p = 0.5027`).
  - **Relabeling transportability (`W39-A2`):** Raw Gematria Primus `0..28` beats random `S_29` relabelings (`p_MC = 0.00067`, `0/1,500`), with **~`83%` of the CV log-loss lift coming from `mod 2` parity**.
  - **Narrow interaction falsified (`W39-A1`):** Although `w[-1]%8 == 5` (`{C(5), P(13), NG(21)}`) is individually elevated exclusively at `k = 5` (`W38-B`: `22/166 = 13.25%` vs `5.44%`, `p = 0.00130`), the narrow joint predicate $H(w) = [S\equiv 0\pmod 4 \land w_{-1}\equiv 5\pmod 8]$ **fails** global max-16 relabeling correction (`p_max = 0.56644` on `INT`, because `C(5)` is `0/4` inside `S%4==0`) and must **not** be claimed as the exact algorithm.
  - **Constructive Existence Proof (`W34`):** `F7_v2_CleanTwin` demonstrates that a **100%-bijective** (`decode(encode(P)) == P` on all `12,947` runes) 2-layer cipher reproduces all 12 joint LP2 fingerprints down to `RMS = 1.03σ` while passing Wave 33 `zlib-9` and `FFT` indistinguishability.

### 3. Artifact & Transcription Discoveries ([docs/ERRATA.md](docs/ERRATA.md))
- **Clean LP2 Errata Fixed:** `56.jpg/2` (`U+FFFD×3 -> •`) and `Sec 5 L14` (`ᛗᛇᛈ ᛄᚢᛒ` non-break) restore exact corpus parity (`12,947r`, `2,893w`, `86` doublets, `104/2,106` lag-5 hits).
- **`66–68.jpg` Base-60 Pixel Audit (`W13-T3`, `W16-T4B`):** 512/512 glyphs verified pixel-by-pixel against original scans; **10 real errata** documented in `scream314/cicada3301`'s `sexagesimal.bin`/`decimal.txt`; confirmed even 2048-bit payload (`M_BE ≡ 0 mod 16`, NOT an RSA modulus).
- **`32.jpg` `M32` 4×4 Spiral Matrix (`W11-T3`):** 16/16 exact closed form verified: $|3301 - \text{primes}[\text{Fib}(n)]|$ starting at red `3299` (`Fib = [0,1,2,3,5,8,13,21,34,55,89,144,233,377,610,987]`).
- **`50–56.jpg` Babylonian Cuneiform (`W13-T4`):** Decoded as sexagesimal Base-60: Row 1 = `17×60 + 13 = 1033` (`M05` magic constant), Row 2 = `55×60 + 1 = 3301`.
- **Visual & Page Forensics across all `58/58` LP2 JPEGs (`W11-T6`, `W11-T8`):** Identical `DQT[0]` / `sRGB ICC`, zero EOI tails / COM comments / faint watermarks; `24/40/73.jpg` five-dot constellations are exact Klein-4 reflections (`<= 0.3 px`); all 16 vine pages (`57–72.jpg`) share one bit-for-bit static template (`3` black + `2` manually white-filled hollow berries on left vs `5` black on right).

---

## Quick Start (100% Self-Contained Reproduction)

```bash
pip install -r requirements.txt

# 1. Fast (~1s) verification of dataset SHA-256, Layer-1/2 counters, M32 & cuneiform
python scripts/reproduce_key_findings.py

# 2. Run flagship closing suites (all include passing positive controls!)
python scripts/wave39_round4_discriminating_suite.py     # ~38s: W39-A1/A2 + W39-B (5/5 controls PASS)
python scripts/wave38_glm54_followup_suite.py            # ~8s:  Quagmire + m8==5 + S(P)-autokey
python scripts/wave37_l1_calibrated_masked.py            # ~85s: -1-masked Diff-IoC P<=512 (7/7 controls PASS)
python scripts/wave37_opus_gpt_suite.py                  # ~95s: Joint Mode-C Holm/max-Z + mirror involutions
python scripts/wave35_three_models_discriminating_suite.py
python scripts/wave34_f7v2_clean_reversible_twin.py      # 100%-bijective constructive twin (RMS=1.03 sigma)
python scripts/wave33_fundamental_audit_and_indistinguishability.py
python scripts/wave29a_doublet_lag5_coupling_forensics.py
```

---

## Repository Layout

| Path | Description |
|---|---|
| `README.md` / `README.ru.md` | English and Russian overviews with quick-start commands |
| `HANDOFF.md` | Complete Waves 1–39 technical reference & falsified-families registry |
| `data/lp2_clean.json` | Errata-clean 14-section LP2 dataset (`12,947r`, `2,893w`, SHA-256 verified) + 1841 PD Emerson control runes |
| `data/gematria_primus.json` | Standard 29-rune Gematria Primus mapping (`index`, `rune`, `latin`, `prime`, `atbash`) |
| `docs/ERRATA.md` | Transcription errata, 10 `sexagesimal.bin` pixel diffs, `M32` & cuneiform decodes, visual audit |
| `docs/CONSENSUS_ROUND5.md` | Multi-model closing consensus across Rounds 1–5 (`Waves 35–39`) |
| `docs/reports/` | Detailed wave reports (`Wave 35`, `Wave 36`, `Waves 37–38`, `Wave 39`) |
| `scripts/lp2_loader.py` | Clean shared dataset loader with strict count assertions |
| `scripts/reproduce_key_findings.py` | 1-second verification of all headline empirical numbers |
| `scripts/wave*.py` | 8 self-contained, positive-control-calibrated flagship test suites (`W29A`, `W33–W39`) |

## License
MIT License — see [LICENSE](LICENSE). The *Liber Primus* rune transcription is publicly distributed Cicada 3301 puzzle material (2014); the small synthetic control text uses public-domain Ralph Waldo Emerson (*Self-Reliance*, 1841).
