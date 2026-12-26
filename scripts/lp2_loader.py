"""Shared, zero-dependency loader for the errata-clean Liber Primus LP2 dataset."""
import json
import os
import re
import numpy as np

GP = "ᚠᚢᚦᚩᚱᚳᚷᚹᚻᚾᛁᛄᛇᛈᛉᛋᛏᛒᛖᛗᛚᛝᛟᛞᚪᚫᚣᛡᛠ"
LATIN = [
    "F", "U", "TH", "O", "R", "C", "G", "W", "H", "N", "I", "J", "EO", "P",
    "X", "S", "T", "B", "E", "M", "L", "NG", "OE", "D", "A", "AE", "Y", "IA", "EA",
]
PRIMES = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
]
IX = {c: i for i, c in enumerate(GP)}

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LP2_JSON_PATH = os.path.join(REPO_ROOT, "data", "lp2_clean.json")


def load_lp2_compat_dict(json_path: str = LP2_JSON_PATH) -> dict:
    """Return a dict matching the historical campaign lp2_data structure."""
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    sections = []
    for sec in raw["sections"]:
        clean_lines = [re.sub(r"\ufffd+", "•", ln) for ln in sec["lines"]]
        words_sec = []
        word_lens = []
        line_word_starts = []
        seq = []
        for ln in clean_lines:
            line_word_starts.append(len(words_sec))
            for tok in re.split(r"[•]+", ln):
                w = [IX[ch] for ch in tok if ch in IX]
                if w:
                    words_sec.append(w)
                    word_lens.append(len(w))
                    seq.extend(w)
        sections.append({
            "idx": sec["idx"],
            "name": sec["name"],
            "lines": clean_lines,
            "words": words_sec,
            "word_lens": word_lens,
            "line_word_starts": line_word_starts,
            "seq": np.array(seq, dtype=np.int32),
        })

    emerson = np.array(raw["emerson_control_runes_pd1841"], dtype=np.int32)
    return {
        "sections": sections,
        "emerson_runes": emerson,
        "counts": raw["counts"],
        "sha256_rune_indices": raw["sha256_rune_indices"],
    }


def load_lp2_words(json_path: str = LP2_JSON_PATH):
    """Return (words_list, full_runes_array, sec_runes_list) with strict assertions."""
    d = load_lp2_compat_dict(json_path)
    words = []
    sec_runes = []
    for si, s in enumerate(d["sections"]):
        sr = []
        for li, ln in enumerate(s["lines"]):
            lr = [IX[ch] for ch in ln if ch in IX]
            if lr:
                sr.extend(lr)
            for tok in re.split(r"[•]+", ln):
                w = [IX[ch] for ch in tok if ch in IX]
                if w:
                    words.append({
                        "wi": len(words),
                        "si": si,
                        "li": li,
                        "w": np.array(w, dtype=np.int32),
                        "L": len(w),
                    })
        sec_runes.append(np.array(sr, dtype=np.int32))
    full_lp2 = np.concatenate(sec_runes)
    n_pairs5 = sum(max(0, w["L"] - 5) for w in words)
    n_hits5 = sum(1 for w in words for p in range(w["L"] - 5) if w["w"][p] == w["w"][p + 5])
    assert len(words) == 2893 and len(full_lp2) == 12947
    assert n_pairs5 == 2106 and n_hits5 == 104
    return words, full_lp2, sec_runes
