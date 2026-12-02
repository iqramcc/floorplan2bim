"""Resume, checksum-verify and safely extract the official CubiCasa5K archive.

Standard library only: python -m scripts.download_cubicasa --root data/cubicasa5k
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import time
import urllib.request
import zipfile

URL = 'https://zenodo.org/api/records/2613548/files/cubicasa5k.zip/content'
SIZE = 5469495706
MD5 = '0ce0b203d1e3c125b51087b219bd23b9'
COUNTS = {'train': 4200, 'val': 400, 'test': 400}


def validate_layout(root: Path, expected=COUNTS):
    seen = set()
    counts = {}
    for split, n in expected.items():
        entries = (root / f'{split}.txt').read_text().splitlines()
        ids = [line.strip().strip('/') for line in entries if line.strip()]
        if len(ids) != n or len(set(ids)) != n or seen.intersection(ids):
            raise ValueError(f'{split}: expected {n} unique disjoint entries; found {len(ids)}')
        for ident in ids:
            parts = PurePosixPath(ident).parts
            if '..' in parts or '\\' in ident:
                raise ValueError(f'Unsafe split path: {ident}')
            for name in ('F1_scaled.png', 'model.svg'):
                if not (root / ident / name).is_file():
                    raise ValueError(f'Missing {root / ident / name}')
        seen.update(ids)
        counts[split] = n
    return counts


def checksum(path: Path):
    h = hashlib.md5()  # publisher's integrity checksum; not used for authentication
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, destination: Path, size: int, md5: str, retries=4):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size == size and checksum(destination) == md5:
            return destination
        raise ValueError(f'Existing archive fails checksum: {destination}; move it aside and retry')
    partial = destination.with_suffix(destination.suffix + '.part')
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset > size:
            raise ValueError(f'Oversized partial download: {partial}; move it aside and retry')
        if offset == size:
            break
        headers = {'User-Agent': 'RasterToBimAi-dataset/1.0', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=60) as response:
                append = response.status == 206
                if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Server returned an incorrect byte range')
                # A server may ignore Range: overwrite the partial, never append a full response.
                done = offset if append else 0
                last = time.monotonic()
                with partial.open('ab' if append else 'wb') as f:
                    while chunk := response.read(1024**2):
                        f.write(chunk)
                        done += len(chunk)
                        if done > size:
                            raise ValueError('Download exceeds the published archive size')
                        if time.monotonic() - last > 5:
                            print(f'Dataset: {done / size:.1%} ({done / 1024**3:.2f} GiB)', flush=True)
                            last = time.monotonic()
            if partial.stat().st_size == size:
                break
        except (OSError, TimeoutError) as exc:
            if attempt + 1 == retries:
                raise RuntimeError(f'Download interrupted; rerun to resume {partial}') from exc
            print(f'Download retry {attempt + 1}: {exc}', flush=True)
            time.sleep(min(2 ** attempt, 8))
    if not partial.exists() or partial.stat().st_size != size or checksum(partial) != md5:
        raise ValueError(f'Archive checksum/size failed: {partial}; move it aside and retry')
    partial.replace(destination)
    return destination


def extract(archive: Path, root: Path, expected=COUNTS):
    if root.exists():
        raise ValueError(f'Refusing to overwrite existing dataset directory: {root}')
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.cubicasa-extract-', dir=root.parent) as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(archive) as zf:
            for entry in zf.infolist():
                path = PurePosixPath(entry.filename)
                mode = entry.external_attr >> 16
                if path.is_absolute() or '..' in path.parts or '\\' in entry.filename or stat.S_ISLNK(mode):
                    raise ValueError(f'Unsafe ZIP entry: {entry.filename}')
            required = sum(e.file_size for e in zf.infolist())
            if shutil.disk_usage(root.parent).free < required + 1024**3:
                raise RuntimeError(f'Need {required / 1024**3 + 1:.1f} GiB free for extraction')
            zf.extractall(tmp)
        candidates = [p.parent for p in tmp.rglob('train.txt') if (p.parent/'val.txt').exists()]
        if len(candidates) != 1:
            raise ValueError('Cannot identify a unique CubiCasa dataset root in ZIP')
        validate_layout(candidates[0], expected)
        candidates[0].rename(root)  # publish only a complete tree
    return root


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=Path(os.getenv('FP_CUBICASA_ROOT', 'data/cubicasa5k')))
    ap.add_argument('--archive', type=Path, default=Path('data/cubicasa5k.zip'))
    args = ap.parse_args()
    args.root = args.root.expanduser().resolve()
    args.archive = args.archive.expanduser().resolve()
    args.root.parent.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.root.parent / '.cubicasa-download.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.root.exists():
            print(f'Existing dataset verified: {validate_layout(args.root)} at {args.root}')
            print('Existing-tree check verifies layout; archive integrity requires its publisher checksum.')
            return
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        remaining = SIZE - min(SIZE, args.archive.with_suffix('.zip.part').stat().st_size) if args.archive.with_suffix('.zip.part').exists() else SIZE
        if not args.archive.exists() and shutil.disk_usage(args.archive.parent).free < remaining + 1024**3:
            raise RuntimeError('Insufficient space for the 5.47 GB archive')
        download(URL, args.archive, SIZE, MD5)
        extract(args.archive, args.root)
        (args.root / 'download_provenance.json').write_text(json.dumps({
            'doi': '10.5281/zenodo.2613548', 'url': URL, 'md5': MD5,
            'size': SIZE, 'license': 'See the official dataset record and accompanying license',
        }, indent=2))
        print(f'Ready: {args.root}')


if __name__ == '__main__':
    main()
