"""CubiCasa5K adapter — maps the official nested layout onto the flat (id, png, svg)
triples the rest of the pipeline expects.

Why this exists
---------------
`build_lmdb._list_pairs()` assumes a flat export:  IMAGES_DIR/<id>.png + SVG_DIR/<id>.svg.
CubiCasa5K ships nested, with its own split files:

    <root>/<category>/<id>/F1_scaled.png
    <root>/<category>/<id>/model.svg
    <root>/{train,val,test}.txt        # one "/category/id/" per line

We consume the **official** split files rather than re-splitting. That is the whole
reproducibility argument: anyone can download the same zip and rebuild the same
train/val/test partition without trusting our shuffle seed.

Sample ids are derived as "<category>__<id>" so they stay unique and filesystem-safe
across the three quality categories.
"""
from __future__ import annotations

from pathlib import Path

from src.config import (
    CUBICASA_ROOT, CUBICASA_SPLITS, CUBICASA_IMAGE_NAME, CUBICASA_SVG_NAME,
)

SPLITS = ("train", "val", "test")


def sample_id(rel_dir: str) -> str:
    """'/high_quality_architectural/1191/' → 'high_quality_architectural__1191'."""
    parts = [p for p in rel_dir.strip().strip("/").split("/") if p]
    return "__".join(parts)


def read_split_file(split: str) -> list[str]:
    """Raw relative directory entries for one official split."""
    if split not in CUBICASA_SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    path = CUBICASA_SPLITS[split]
    if not path.is_file():
        raise FileNotFoundError(
            f"CubiCasa5K split file not found: {path}\n"
            f"Expected the dataset at {CUBICASA_ROOT}. Download it from Zenodo "
            f"(10.5281/zenodo.2613548) and extract, or set FP_CUBICASA_ROOT."
        )
    with open(path) as f:
        return [ln.strip() for ln in f if ln.strip()]


def list_split(split: str, *, strict: bool = False) -> list[tuple[str, Path, Path]]:
    """(sample_id, png_path, svg_path) triples for one official split.

    Entries whose PNG or SVG is missing are skipped (and counted) unless strict.
    """
    triples: list[tuple[str, Path, Path]] = []
    missing: list[str] = []
    for rel in read_split_file(split):
        d = CUBICASA_ROOT / rel.strip("/")
        png, svg = d / CUBICASA_IMAGE_NAME, d / CUBICASA_SVG_NAME
        if png.is_file() and svg.is_file():
            triples.append((sample_id(rel), png, svg))
        else:
            missing.append(rel)

    if missing:
        msg = f"[cubicasa] {split}: {len(missing)} of {len(missing) + len(triples)} entries missing files (e.g. {missing[:3]})"
        if strict:
            raise FileNotFoundError(msg)
        print(msg)
    return triples


def split_counts() -> dict[str, int]:
    """Resolved sample count per split — use to sanity-check against 4200/400/400."""
    return {s: len(list_split(s)) for s in SPLITS}


def validate_splits() -> dict:
    """Require complete, unique, disjoint official-size partitions."""
    result = {s: list_split(s, strict=True) for s in SPLITS}
    seen = set()
    for split, expected in (("train", 4200), ("val", 400), ("test", 400)):
        ids = [row[0] for row in result[split]]
        if len(ids) != expected or len(set(ids)) != len(ids):
            raise ValueError(f"{split}: expected {expected} unique samples, got {len(ids)}")
        if seen.intersection(ids):
            raise ValueError(f"Split leakage in {split}")
        seen.update(ids)
    return result
