"""Audit explicit room-subtype coverage before building training caches.

Unknown tokens, malformed SVGs, and empty annotations fail the gate. Explicit
residual-class mappings are counted as covered; coverage is not semantic quality.
See docs/TAXONOMY.md. Use --split train for development or --split all for a frozen
schema coverage check. --limit is a quick diagnostic, not a full-corpus pass.
"""
from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from src.config import DATASET, SVG_DIR, SVG_SUBTYPE_TO_FUSE, INDEX_TO_LABEL

_SVG_NS = "{http://www.w3.org/2000/svg}"


def _iter_class_attrs(svg_path: Path):
    """Yield every `class` attribute string in the document."""
    try:
        root = ET.parse(svg_path).getroot()
    except ET.ParseError as e:
        raise ValueError(f"Invalid SVG {svg_path}: {e}") from e
    for el in root.iter():
        cls = el.get("class")
        if cls:
            yield cls


def collect(svgs: list[Path]) -> tuple[Counter, Counter]:
    """Return (space_subtype_counts, first_word_counts) across the corpus."""
    space_tokens: Counter = Counter()
    first_words: Counter = Counter()
    for i, svg in enumerate(svgs, 1):
        if i % 250 == 0:
            print(f"  …{i}/{len(svgs)}")
        for cls in _iter_class_attrs(svg):
            words = cls.split()
            if not words:
                continue
            first_words[words[0]] += 1
            if words[0] == "Space":
                # "Space LivingRoom" → LivingRoom; bare "Space" → <none>
                space_tokens[words[1] if len(words) > 1 else "<none>"] += 1
    return space_tokens, first_words


def report(space_tokens: Counter, first_words: Counter) -> int:
    known = set(SVG_SUBTYPE_TO_FUSE)
    total = sum(space_tokens.values())

    print("\n" + "=" * 68)
    print("TOP-LEVEL GROUP TYPES (first word of class attr)")
    print("=" * 68)
    for w, n in first_words.most_common(15):
        print(f"  {w:<24} {n:>8}")

    mapped   = {t: n for t, n in space_tokens.items() if t in known}
    unmapped = {t: n for t, n in space_tokens.items() if t not in known}
    n_unmapped = sum(unmapped.values())

    print("\n" + "=" * 68)
    print(f"Space SUBTYPES — {len(space_tokens)} distinct, {total} groups total")
    print("=" * 68)
    print(f"\n  MAPPED ({sum(mapped.values())} groups, {len(mapped)} tokens):")
    for t, n in sorted(mapped.items(), key=lambda kv: -kv[1]):
        idx = SVG_SUBTYPE_TO_FUSE[t]
        print(f"    {t:<22} {n:>7}  → {idx:>2} {INDEX_TO_LABEL.get(idx,'?')}")

    print(f"\n  UNMAPPED → silently forced to 10/Undefined "
          f"({n_unmapped} groups, {len(unmapped)} tokens):")
    if not unmapped:
        print("    (none)")
    for t, n in sorted(unmapped.items(), key=lambda kv: -kv[1]):
        share = n / total if total else 0.0
        print(f"    {t:<22} {n:>7}  {share:6.2%}")

    frac = n_unmapped / total if total else 0.0
    print("\n" + "=" * 68)
    print(f"VERDICT: {frac:.2%} of Space groups are unmapped → Undefined")
    print("=" * 68)
    if n_unmapped or total == 0:
        print(
            "\n  FAIL — unknown tokens or empty annotations; review taxonomy.\n"
            "  Review SVG_SUBTYPE_TO_FUSE in src/config.py before building LMDBs.\n"
            "  Preserve ambiguous semantics; do not map rooms just to improve coverage."
        )
        return 1
    print("\n  PASS — vocabulary coverage is acceptable.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=DATASET, choices=["cubicasa5k", "legacy"])
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="Only scan N files (0 = all).")
    args = ap.parse_args()

    if args.dataset == "cubicasa5k":
        from src.cubicasa import SPLITS, list_split
        splits = SPLITS if args.split == "all" else (args.split,)
        svgs = [svg for s in splits for (_id, _png, svg) in list_split(s, strict=True)]
    else:
        svgs = sorted(SVG_DIR.glob("*.svg"))

    if not svgs:
        raise SystemExit("No SVGs found — is the dataset downloaded and extracted?")
    if args.limit:
        svgs = svgs[: args.limit]

    print(f"Scanning {len(svgs)} SVG files ({args.dataset}, split={args.split})…")
    space_tokens, first_words = collect(svgs)
    return report(space_tokens, first_words)


if __name__ == "__main__":
    raise SystemExit(main())
