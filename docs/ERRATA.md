# Transcription Errata, Artifact Decodes & Full-Page Visual Audit (`17.jpg`–`74.jpg`)

## 1. LP2 Rune Transcription Errata (`data/lp2_clean.json`)

Cross-checked rune-by-rune against independent community transcriptions (`rtkd/iddqd` `liber-primus__transcription--master.txt` — **`12,946 / 12,947` = `99.992%` agreement** — and the 2014 `cijhho` text archive):

1. **`56.jpg/2` (`Sec 10`):** In `pages_and_ciphers.md`, a corrupted `U+FFFD × 3` sequence occurs at a word separator and must be restored to `•`.
2. **`Sec 5` line 14 (`ᛗᛇᛈ ᛄᚢᛒ`):** The whitespace inside this token is not a dot word-break (`•`) on the original ink.

Applying these two fixes yields exact corpus counts (SHA-256 of raw `0..28` index bytes: `9ec8a07c32c0fc2b792e705c5b939899997053b75be8a7a466db5768b3b26094`):
- **Sections:** `14` (`Sec 0..13`, pages `17.jpg`–`72.jpg`)
- **Lines:** `173`
- **Words:** `2,893`
- **Runes:** `12,947`
- **Adjacent doublets:** `86 / 12,933` (`0.665%`, `z = -17.35`)
- **Within-word lag-5 pairs / hits:** `104 / 2,106` (`4.938%`, `z = +3.74`)

---

## 2. `66–68.jpg` Base-60 Block: 512/512 Pixel Verification & 10 Community Repo Errata (`W13-T3`, `W16-T4B`)

Direct pixel-level inspection of all 512 Base-60 glyphs (`256` two-character tokens `00..4F` = `256` bytes = `2,048` bits) on original `66.jpg`, `67.jpg`, and `68.jpg` scans (distinguishing `l` ascenders protruding `+6..7 px` above the `h = 67 px` capline vs flush `I`):
- **10 real transcription errata** were identified in `scream314/cicada3301`'s `sexagesimal.bin` / `decimal.txt` relative to the original page ink:
  - Token `#25`: ink is `3I`
  - Token `#45`: ink is `1l`
  - Token `#50`: ink is `0l`
  - Token `#165`: ink is `0I`
  - Token `#170`: ink is `4E`
  - Token `#172`: ink is `2S`
  - Token `#175`: ink is `0I`
  - Token `#182`: ink is `2l`
  - Token `#199`: ink is `0l`
  - Token `#246`: ink is `3I`
- **Payload properties:** Byte range `[0..255]`, `161/256` unique values (exact IID expectation `162.0`), NIST Monobit `z = -0.31`, Runs `z = +1.02`, byte `χ² = 254.0` (`df = 255`). `M_BE = 0xcb...50` is **even (divisible by 16)** and `M_LE` is divisible by `3, 7, 11` — ruling out an RSA-2048 public modulus (consistent with ciphertext, signature, or hash digest block).

---

## 3. `32.jpg` `M32` 4×4 Spiral Matrix — 16/16 Exact Closed Form (`W11-T3`, `W11-T7`)

Visually verified on `32.jpg`: `3299` is printed in **red ink** at `(1, 1)`, marking the clockwise spiral start. Every single entry (`16/16`) obeys:

$$M_{32}(n) = \left|3301 - p_{\text{Fib}(n)}\right|, \qquad \text{Fib} = [0, 1, 2, 3, 5, 8, 13, 21, 34, 55, 89, 144, 233, 377, 610, 987]$$

using 0-indexed primes ($p_0 = 2, p_1 = 3, \dots, p_{610} = 4507, p_{987} = 7817$), reproducing `|3301 - 4507| = 1206` and `|3301 - 7817| = 4516` identically.

---

## 4. `50–56.jpg` Babylonian Cuneiform Stamp (`W13-T4`)

Pixel comparison confirms all 7 pages (`50–56.jpg`) use one identical 6-glyph Babylonian cuneiform stamp (`MAD = 0.00`). Reading the wedges in Babylonian sexagesimal (Base-60):
- **Row 1:** `(10 + 7) : (10 + 3)` = $17 \times 60 + 13 = \mathbf{1033}$ (exact magic constant of solved `05.jpg` `M05`)
- **Row 2:** `(50 + 5) : (1)` = $55 \times 60 + 1 = \mathbf{3301}$

---

## 5. Full `58/58` LP2 Page Image & Glyph-Geometry Audit (`W11-T4`, `W11-T6`, `W11-T8`, `W23C-T2`)

- **Metadata (`17.jpg`–`74.jpg`):** All `58/58` original JPEGs are `2400×3600`, share identical luminance quantization table `DQT[0] = a3a96add` and `sRGB ICC = e409cef1`, with **0** EOI trailing bytes, **0** `COM` comments, and **0** hidden faint pixels/watermarks (`23` pages without red ink are saved as 1-channel grayscale `mode=L`).
- **Five-dot constellations (`24.jpg`, `40.jpg`, `73.jpg`):** Exact Klein-4 ($V_4$) reflections of one identical stamp to within `0.3 px`: `40 = flipY(24)`, `73 = flipX(24)`, `40 = rot180(73)`.
- **Vine border template (`57.jpg`–`72.jpg`):** All 16 vine pages are bit-for-bit identical on their borders (`0` diffs `> 40`), carrying one static post-rasterization edit: the right vine has a 5-berry black pentagon (`11111`), while on the mirrored left vine 2 berries were manually flood-filled white (`01110`), leaving 1-px anti-aliased gray halos (`3` black + `2` hollow rings).
- **24.jpg red footer erratum:** Contains a red four-dot diamond `⁘` splitting it into `[2, 4] ⁘ [3, 2, 3]`.
- **Glyph-geometry stego check (`W23C-T2`):** Automated 1-to-1 glyph segmentation across `12` pages (`126` exact lines, `2,831` individually aligned runes, 9 rune-identity-normalized geometric features) is flat across all 6 target contrasts after Bonferroni correction (`p = 0.082..0.880`).
