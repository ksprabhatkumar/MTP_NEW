"""Inventory manifested target files only; never scores or loads model code.

This preflight is intentionally separate from the evaluator. It must be run
only after its explicit review token is approved. The first hashes it records
are first-observed baselines, not proof of historical identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


CONFIRM = "TARGET_INVENTORY_REVIEWED_BY_USER"


def _sha256(path: Path) -> str:
    digest=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(manifest_path, project_root, output, expected_manifest_sha256: str,
              confirmation: str) -> dict:
    if confirmation!=CONFIRM:
        raise PermissionError(f"explicit inventory review token required: --confirm-inventory {CONFIRM}")
    manifest_path=Path(manifest_path).expanduser().resolve()
    root=Path(project_root).expanduser().resolve()
    out=Path(output).expanduser().resolve()
    if not manifest_path.is_file(): raise FileNotFoundError(manifest_path)
    if not root.is_dir(): raise FileNotFoundError(root)
    if out.exists(): raise FileExistsError(f"inventory output must be fresh: {out}")
    if len(expected_manifest_sha256)!=64 or any(c not in '0123456789abcdefABCDEF' for c in expected_manifest_sha256):
        raise ValueError('expected manifest SHA-256 must be 64 hexadecimal characters')
    manifest_digest=_sha256(manifest_path)
    if manifest_digest.lower()!=expected_manifest_sha256.lower():
        raise ValueError(f'manifest SHA-256 mismatch; expected {expected_manifest_sha256.lower()}, observed {manifest_digest}')
    data=json.loads(manifest_path.read_text(encoding="utf-8"))
    records=[]
    expected=[]
    for condition in data.get("target_artifact_map",[]):
        for artifact in condition.get("recordings",[]):
            for role,key in (("original_log","original_expected_path"),("cached_npz","cached_expected_path")):
                rel=Path(artifact[key])
                path=(root/rel).resolve()
                if not path.is_relative_to(root): raise ValueError(f"manifest path escapes project root: {rel}")
                expected.append((condition,artifact,role,rel,path))
    if len(expected)!=34: raise ValueError(f"expected 34 manifested files, found {len(expected)}")
    all_paths=[str(item[3]).casefold() for item in expected]
    if any(not p for p in all_paths) or len(set(all_paths))!=34:
        raise ValueError('manifest file paths are empty or duplicated')
    for condition,artifact,role,rel,path in expected:
        row={"subject":condition["heldout_subject"],"condition":condition["condition"],
             "recording":artifact["manifest_source"],"role":role,"path":rel.as_posix(),
             "expected_windows":artifact["expected_windows"],"exists":path.is_file(),
             "historical_identity_verified":False}
        if role=='original_log':
            frozen=artifact.get('manifest_fingerprint_only') or {}
            row['saved_fingerprint']={'bytes':frozen.get('bytes'),'mtime_ns':frozen.get('mtime_ns'),
                                      'version':frozen.get('version')}
        else:
            row['saved_fingerprint']=None
        if path.is_file():
            stat=path.stat()
            row.update(size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                       nonempty=stat.st_size>0,first_observed_sha256=_sha256(path))
            frozen=row['saved_fingerprint']
            if frozen is not None:
                row['size_matches_saved_fingerprint']=stat.st_size==frozen.get('bytes')
                row['mtime_ns_matches_saved_fingerprint']=stat.st_mtime_ns==frozen.get('mtime_ns')
                row['preprocessing_version_matches_saved_fingerprint']=frozen.get('version')==1
                row['timestamp_drift']=not row['mtime_ns_matches_saved_fingerprint']
                row['historical_content_identity_available']=False
        else:
            row.update(nonempty=False,historical_content_identity_available=False,
                       error="missing manifested path")
        records.append(row)
    present_nonempty=all(r["exists"] and r["nonempty"] for r in records)
    originals=[r for r in records if r['role']=='original_log' and r['exists']]
    caches=[r for r in records if r['role']=='cached_npz']
    original_checks={
      'recordings':len(originals),
      'size_match_count':sum(bool(r.get('size_matches_saved_fingerprint')) for r in originals),
      'size_mismatch_paths':[r['path'] for r in originals if r.get('size_matches_saved_fingerprint') is False],
      'mtime_match_count':sum(bool(r.get('mtime_ns_matches_saved_fingerprint')) for r in originals),
      'timestamp_drift_paths':[r['path'] for r in originals if r.get('timestamp_drift')],
      'historical_content_sha256_available':False,
      'interpretation':'size or timestamp differences are metadata discrepancies; first-observed hashes do not establish historical content identity'}
    passed=present_nonempty
    result={"schema_version":1,"passed_inventory_presence":passed,
      "kind":"inventory_only_no_npz_parsing_no_model_inference_no_scoring",
      "manifest_id":data.get("manifest_id"),"manifest_path":manifest_path.as_posix(),
      "manifest_sha256":manifest_digest,
      "first_observed_at_utc":datetime.now(timezone.utc).isoformat(),
      "records":records,"record_count":len(records),"missing_count":sum(not r["exists"] for r in records),
      "nonempty_count":sum(bool(r.get('nonempty')) for r in records),
      "unique_path_count":len(set(all_paths)),
      "role_counts":{"original_log":len([r for r in records if r['role']=='original_log']),
                     "cached_npz":len(caches)},
      "expected_window_totals":{"original_log":sum(int(r['expected_windows']) for r in records if r['role']=='original_log'),
                                "cached_npz":sum(int(r['expected_windows']) for r in caches)},
      "original_log_saved_fingerprint_comparison":original_checks,
      "historical_identity_verified":False,
      "provenance_note":"Hashes are baselines from the first authorized inventory. They do not establish historical identity or prove that earlier model runs read these bytes."}
    out.mkdir(parents=True,exist_ok=False)
    (out/"inventory.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--project-root",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--expected-manifest-sha256",required=True)
    parser.add_argument("--confirm-inventory",required=True)
    args=parser.parse_args(argv)
    result=inventory(args.manifest,args.project_root,args.output,
                     args.expected_manifest_sha256,args.confirm_inventory)
    print(json.dumps({k:result[k] for k in ("passed_inventory_presence","record_count","missing_count","historical_identity_verified")}))
    return 0 if result["passed_inventory_presence"] else 1


if __name__=="__main__":
    raise SystemExit(main())
