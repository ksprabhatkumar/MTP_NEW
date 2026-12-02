"""Restore exact pinned bytes from a checked archive; preserve prior files."""
import argparse,hashlib,json,shutil,sys,zipfile
from pathlib import Path

def digest(data):return hashlib.sha256(data).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[2]
    bundle=root/'dependency_bundles/t13_reference_r29'
    manifest=json.loads((bundle/'manifest.json').read_text())
    archive=bundle/'reference_payload.zip'
    assert digest(archive.read_bytes())==manifest['archive_sha256'],'Archive checksum mismatch'
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==set(manifest['files']),'Unexpected archive contents'
        payload={n:z.read(n) for n in z.namelist()}
    for name,data in payload.items():
        assert Path(name).name==name and '/' not in name and '\\' not in name
        assert digest(data)==manifest['files'][name],name
    meta=json.loads(payload['reference.json'])
    assert meta['commit']=='e9594ce1c732d97440f0332fdc43170a2294dbfa'
    for name,expected in meta['hashes'].items():assert digest(payload[Path(name).name])==expected,name
    print('Pinned reference archive and all payload hashes verified',flush=True)
    if a.verify_only:return
    dest=root/'experiments/t11_core_confirmation/reference'
    record=root/'results/t13_reference_repair_r29'
    record.mkdir(parents=True,exist_ok=False)
    backup=record/'previous_reference';backup.mkdir()
    before={}
    if dest.exists():
        for path in dest.iterdir():
            if path.is_file():
                shutil.copy2(path,backup/path.name);before[path.name]=digest(path.read_bytes())
    (record/'before.json').write_text(json.dumps(before,indent=2)+'\n')
    dest.mkdir(parents=True,exist_ok=True)
    for name,data in payload.items():
        (dest/name).write_bytes(data)
        assert digest((dest/name).read_bytes())==manifest['files'][name]
    sys.path.insert(0,str(root))
    from experiments.t13_comparators.author import verify_sources
    vendors=verify_sources()
    report=dict(passed=True,commit=meta['commit'],files=manifest['files'],vendor_files_verified=len(vendors),backup=str(backup),full_authorized=False)
    (record/'repair.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Reference restored; full source integrity passed. Previous files preserved:',backup,flush=True)

if __name__=='__main__':main()
