"""Content-addressed provenance and atomic artifact writes."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path
from src.eval.dataset import sha256
ROOT = Path(__file__).resolve().parents[2]


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + '\n')
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def provenance(config):
    sources = sorted(set(ROOT.glob('src/**/*.py')) | set(ROOT.glob('web2/*.py')) | set(ROOT.glob('scripts/*.py')) | set(ROOT.glob('specs/*.ids')) | {ROOT/'cleanup.py', ROOT/'ifc.py', ROOT/'mapping.json'})
    return {'git_sha': subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
            'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in sources}, 'config': config,
            'packages': {name: importlib.metadata.version(name) for name in ('numpy','scipy','shapely','scikit-image','torch','ifcopenshell','ifctester','Pillow')}}


def verified_record(folder, key):
    path = Path(folder)/'result.json'
    if not path.exists(): return None
    record = read_json(path)
    if record.get('cache_key') != key: return None
    for relative, checksum in record.get('artifact_sha256', {}).items():
        target = Path(folder)/relative
        if not target.is_file() or sha256(target) != checksum: return None
    for relative, checksum in record.get('shared_artifact_sha256', {}).items():
        target = Path(folder).parent/relative
        if not target.is_file() or sha256(target) != checksum: return None
    return record


def seal_record(folder, record):
    folder = Path(folder)
    record['artifact_sha256'] = {str(p.relative_to(folder)): sha256(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name not in {'result.json'} and not p.name.endswith('.tmp')}
    write_json(folder/'result.json', record)
