from __future__ import annotations

"""
Labelled ASCII sprite bank for the Looped World Model.

Source: huggingface.co/datasets/apehex/ascii-art (hand-drawn, per-category
parquet files). Each apehex *category* (animals, food-and-drinks, music, ...) is
used as a semantic **label**, which is what gives the LoopWM something to master
on the "meaning" axis in addition to the "art" (pixel/cell) axis.

The bank is normalised to a compact glyph grid so it can be dropped onto the
world canvas (loopwm/world.py). Everything is cached to data/apehex/ as a single
npz so runs are deterministic and offline after the first download. If the
download is unavailable, we fall back to the local hand-drawn cats
(ascii-cat-llm-finetuning) under the single label "cat".
"""

import io
import json
import os
from pathlib import Path

import numpy as np

# Curated categories: visually distinct, small enough to fit the canvas, and
# semantically separable for the meaning head.
CATEGORIES = [
    "animals",
    "food-and-drinks",
    "music",
    "nature",
    "buildings-and-places",
    "computers",
]

_PKG = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LOOPWM_DATA", str(_PKG.parent / "data")))
# Optional local fallback if the apehex download is unavailable: point this at a
# tree of <id>/content.txt ASCII files (e.g. the ascii-cat dataset).
CAT_FALLBACK = Path(os.environ.get("LOOPWM_CAT_FALLBACK", ""))

# Sprite bounding box on the canvas. Kept small so the gravity dynamics have room
# to fall and so the model stays tiny.
SPR_H, SPR_W = 8, 12
MIN_INK = 6          # at least this many non-space cells -> a real drawing
MAX_SPRITES_PER_CAT = 220


def _clean_lines(art: str) -> list[str]:
    art = art.replace("\t", "    ").replace("\r", "")
    lines = art.split("\n")
    # drop fully blank leading/trailing rows
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _crop_to_box(art: str):
    """Return an (SPR_H, SPR_W) uint8 latin-1 grid if the art fits, else None."""
    lines = _clean_lines(art)
    if not lines:
        return None
    # trim a common left margin
    indents = [len(l) - len(l.lstrip(" ")) for l in lines if l.strip()]
    cut = min(indents) if indents else 0
    lines = [l[cut:] for l in lines]
    h = len(lines)
    w = max((len(l) for l in lines), default=0)
    if h == 0 or w == 0 or h > SPR_H or w > SPR_W:
        return None
    # keep printable ASCII only; reject arts leaning on exotic unicode
    grid = np.full((SPR_H, SPR_W), ord(" "), dtype=np.uint8)
    ink = 0
    for r, l in enumerate(lines):
        for c, ch in enumerate(l):
            o = ord(ch)
            if o < 32 or o > 126:
                if ch.strip():
                    return None  # non-ascii ink -> skip this sprite
                o = ord(" ")
            grid[r, c] = o
            if o != ord(" "):
                ink += 1
    if ink < MIN_INK:
        return None
    return grid


def _find_text_column(table) -> str:
    names = table.column_names
    for cand in ("content", "art", "text", "ascii", "drawing", "data"):
        if cand in names:
            return cand
    # otherwise: the string column whose values most often contain newlines
    best, best_score = None, -1
    for n in names:
        col = table.column(n)
        try:
            sample = [col[i].as_py() for i in range(min(40, len(col)))]
        except Exception:
            continue
        score = sum(1 for s in sample if isinstance(s, str) and "\n" in s)
        if score > best_score:
            best, best_score = n, score
    return best


def _download_category(cat: str):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    fp = hf_hub_download(
        repo_id="apehex/ascii-art",
        filename=f"asciiart/train/{cat}.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(fp)
    col = _find_text_column(table)
    arts = table.column(col).to_pylist()
    grids = []
    for art in arts:
        if not isinstance(art, str):
            continue
        g = _crop_to_box(art)
        if g is not None:
            grids.append(g)
        if len(grids) >= MAX_SPRITES_PER_CAT:
            break
    return grids


def _load_local_cats():
    grids = []
    if not CAT_FALLBACK.exists():
        return grids
    for d in sorted(CAT_FALLBACK.iterdir()):
        f = d / "content.txt"
        if f.exists():
            g = _crop_to_box(f.read_text(errors="ignore"))
            if g is not None:
                grids.append(g)
    return grids


def build_bank(force: bool = False):
    """Return (grids:uint8[N,SPR_H,SPR_W], labels:int[N], label_names:list[str])."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = DATA_DIR / f"sprite_bank_{SPR_H}x{SPR_W}.npz"
    if cache.exists() and not force:
        z = np.load(cache, allow_pickle=True)
        return z["grids"], z["labels"], list(z["label_names"])

    all_grids, all_labels, names = [], [], []
    try:
        for ci, cat in enumerate(CATEGORIES):
            grids = _download_category(cat)
            if len(grids) < 8:
                continue
            names.append(cat)
            li = len(names) - 1
            for g in grids:
                all_grids.append(g)
                all_labels.append(li)
            print(f"  apehex/{cat}: {len(grids)} sprites")
    except Exception as e:  # offline / hub error -> local fallback
        print(f"  apehex unavailable ({type(e).__name__}: {str(e)[:80]}); using local cats")
        all_grids, all_labels, names = [], [], []

    if not all_grids:
        cats = _load_local_cats()
        names = ["cat"]
        all_grids = cats
        all_labels = [0] * len(cats)
        print(f"  local cats: {len(cats)} sprites")

    grids = np.stack(all_grids).astype(np.uint8)
    labels = np.asarray(all_labels, dtype=np.int64)
    np.savez_compressed(cache, grids=grids, labels=labels,
                        label_names=np.asarray(names, dtype=object))
    print(f"  bank: {len(grids)} sprites across {len(names)} labels -> {cache}")
    return grids, labels, names


if __name__ == "__main__":
    g, y, names = build_bank(force=bool(int(os.environ.get("FORCE", "0"))))
    print("labels:", names)
    print("shape:", g.shape, "label counts:", np.bincount(y).tolist())
    # show one sprite per label
    for li, nm in enumerate(names):
        idx = int(np.where(y == li)[0][0])
        print(f"\n--- {nm} (#{idx}) ---")
        for row in g[idx]:
            print("".join(chr(c) for c in row).rstrip())
