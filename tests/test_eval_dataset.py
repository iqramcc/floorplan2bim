from pathlib import Path
import stat
import zipfile
import pytest
from src.eval.dataset import extract_archive, official_hash_index, sha256


def test_extract_ignores_macos_and_is_repeatable(tmp_path):
    archive=tmp_path/'a.zip'
    with zipfile.ZipFile(archive,'w') as z:
        z.writestr('folder/image.png',b'example');z.writestr('__MACOSX/._x',b'ignore')
    out=tmp_path/'out';a=extract_archive(archive,out);b=extract_archive(archive,out)
    assert a==b and len(a)==1 and a[0]['sha256']==sha256(out/'folder/image.png')
    (out/'folder/image.png').write_bytes(b'changed')
    with pytest.raises(ValueError,match='overwrite'):extract_archive(archive,out)
    assert (out/'folder/image.png').read_bytes()==b'changed'


@pytest.mark.parametrize('name',['../bad','/absolute','a/../../bad','a\\bad'])
def test_reject_path_traversal_before_any_writes(tmp_path,name):
    archive=tmp_path/'a.zip'
    with zipfile.ZipFile(archive,'w') as z:z.writestr('safe',b'ok');z.writestr(name,b'bad')
    with pytest.raises(ValueError,match='unsafe'):extract_archive(archive,tmp_path/'out')
    assert not (tmp_path/'out/safe').exists()


def test_reject_symlinks(tmp_path):
    archive=tmp_path/'a.zip';info=zipfile.ZipInfo('link');info.external_attr=(stat.S_IFLNK|0o777)<<16
    with zipfile.ZipFile(archive,'w') as z:z.writestr(info,'/etc/passwd')
    with pytest.raises(ValueError,match='unsafe'):extract_archive(archive,tmp_path/'out')


def test_hash_index_retains_cross_split_duplicates_without_decoding(tmp_path):
    for split in ('train','val','test'):
        (tmp_path/f'{split}.txt').write_text(f'/category/{split}/\n')
        folder=tmp_path/'category'/split;folder.mkdir(parents=True)
        for name in ('F1_scaled.png','model.svg'):(folder/name).write_bytes(b'opaque metadata hash only')
    index=official_hash_index(tmp_path)
    assert len(index)==1 and {m['split'] for m in next(iter(index.values()))}=={'train','val','test'}
