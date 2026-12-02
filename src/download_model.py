"""Download HRNet-W32 ImageNet weights from HuggingFace and cache in repo.

Run once on any machine that has internet access:

    python -m src.download_model

The weights land in `pretrained/hrnet_w32/` next to the rest of the repo.
After this, `src/model.py` will load from disk instead of hitting the Hub on
every training run (avoids the anonymous-rate-limit warning and the cold-cache
download cost).

The repo is `timm/hrnet_w32.ms_in1k`. We try `model.safetensors` first
(safer + smaller), fall back to `pytorch_model.bin` if the safetensors variant
is missing.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

from src.config import HRNET_HF_REPO_ID, HRNET_LOCAL_DIR, HRNET_LOCAL_CANDIDATES


def _already_cached() -> Path | None:
    for p in HRNET_LOCAL_CANDIDATES:
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def download(force: bool = False) -> Path:
    HRNET_LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    if not force:
        existing = _already_cached()
        if existing is not None:
            print(f"Already cached → {existing}  ({existing.stat().st_size / 1e6:.1f} MB)")
            return existing

    last_err: Exception | None = None
    for filename in ("model.safetensors", "pytorch_model.bin"):
        try:
            print(f"Fetching {HRNET_HF_REPO_ID}/{filename} → {HRNET_LOCAL_DIR}")
            path = hf_hub_download(
                repo_id=HRNET_HF_REPO_ID,
                filename=filename,
                local_dir=str(HRNET_LOCAL_DIR),
                # local_dir_use_symlinks is deprecated in modern hub; force a real copy
                force_download=force,
            )
            p = Path(path)
            print(f"Saved → {p}  ({p.stat().st_size / 1e6:.1f} MB)")
            return p
        except EntryNotFoundError as e:
            print(f"  not found: {filename}")
            last_err = e
        except Exception as e:
            print(f"  failed ({type(e).__name__}): {e}")
            last_err = e

    raise RuntimeError(
        f"Could not download backbone weights from {HRNET_HF_REPO_ID}: {last_err}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if a cached file exists.")
    args = parser.parse_args()
    try:
        download(force=args.force)
    except Exception as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
