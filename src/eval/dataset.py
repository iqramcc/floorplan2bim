"""Safe local dataset ingestion and content-hash split quarantine."""
from __future__ import annotations
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile


def sha256(path: str | Path) -> str:
    digest=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def extract_archive(archive: Path, destination: Path) -> list[dict]:
    """Reject dangerous members before any extraction; never overwrite differences."""
    destination=destination.resolve(); destination.mkdir(parents=True,exist_ok=True)
    records=[]
    with zipfile.ZipFile(archive) as source:
        accepted=[];seen=set()
        for member in source.infolist():
            name=PurePosixPath(member.filename)
            mode=member.external_attr>>16
            if name.is_absolute() or '..' in name.parts or '\\' in member.filename or stat.S_ISLNK(mode):
                raise ValueError(f'unsafe archive member: {member.filename}')
            if member.is_dir() or '__MACOSX' in name.parts or name.name=='.DS_Store' or name.name.startswith('._'):
                continue
            if str(name) in seen:
                raise ValueError(f'duplicate archive member: {name}')
            seen.add(str(name)); target=destination.joinpath(*name.parts)
            if not target.resolve().is_relative_to(destination):
                raise ValueError(f'extraction escapes destination: {name}')
            accepted.append((member,target))
        if sum(m.file_size for m,_ in accepted)>20*1024**3:
            raise ValueError('archive exceeds 20 GiB extraction budget')
        for member,target in accepted:
            with source.open(member) as stream:
                digest=hashlib.sha256(); temporary=target.with_name(target.name+'.extracting')
                target.parent.mkdir(parents=True,exist_ok=True)
                if temporary.exists():
                    raise ValueError(f'stale temporary file: {temporary}')
                try:
                    with temporary.open('xb') as out:
                        for block in iter(lambda:stream.read(1024*1024),b''):
                            digest.update(block);out.write(block)
                    checksum=digest.hexdigest()
                    if target.exists():
                        if sha256(target)!=checksum:
                            raise ValueError(f'refusing to overwrite different file: {target}')
                        temporary.unlink()
                    else:
                        temporary.replace(target)
                finally:
                    if temporary.exists(): temporary.unlink()
            records.append({'path':str(target),'member':member.filename,'size':member.file_size,'sha256':checksum})
    return records


def official_hash_index(root: Path) -> dict[str,list[dict]]:
    """Metadata only, including test: no image decode, parsing or evaluation."""
    index={}
    for split in ('train','val','test'):
        for line in (root/f'{split}.txt').read_text().splitlines():
            sample=line.strip().strip('/')
            if not sample: continue
            for filename in ('F1_scaled.png','model.svg'):
                path=root/sample/filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                index.setdefault(sha256(path),[]).append({'split':split,'sample_id':sample,'kind':filename})
    return index
