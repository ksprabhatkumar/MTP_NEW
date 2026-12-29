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


def inventory(manifest_path, project_root, output, confirmation: str) -> dict:
    if confirmation!=CONFIRM:
        raise PermissionError(f"explicit inventory review token required: --confirm-inventory {CONFIRM}")
    manifest_path=Path(manifest_path).expanduser().resolve()
    root=Path(project_root).expanduser().resolve()
    out=Path(output).expanduser().resolve()
    if not manifest_path.is_file(): raise FileNotFoundError(manifest_path)
    if not root.is_dir(): raise FileNotFoundError(root)
    if out.exists(): raise FileExistsError(f"inventory output must be fresh: {out}")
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
    if not expected: raise ValueError("manifest has no target artifacts")
    for condition,artifact,role,rel,path in expected:
        row={"subject":condition["heldout_subject"],"condition":condition["condition"],
             "recording":artifact["manifest_source"],"role":role,"path":rel.as_posix(),
             "expected_windows":artifact["expected_windows"],"exists":path.is_file(),
             "historical_identity_verified":False}
        if path.is_file():
            stat=path.stat()
            row.update(size_bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,
                       first_observed_sha256=_sha256(path))
        else:
            row["error"]="missing manifested path"
        records.append(row)
    passed=all(r["exists"] for r in records)
    result={"schema_version":1,"passed_inventory_presence":passed,
      "kind":"inventory_only_no_npz_parsing_no_model_inference_no_scoring",
      "manifest_id":data.get("manifest_id"),"first_observed_at_utc":datetime.now(timezone.utc).isoformat(),
      "records":records,"record_count":len(records),"missing_count":sum(not r["exists"] for r in records),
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
    parser.add_argument("--confirm-inventory",required=True)
    args=parser.parse_args(argv)
    result=inventory(args.manifest,args.project_root,args.output,args.confirm_inventory)
    print(json.dumps({k:result[k] for k in ("passed_inventory_presence","record_count","missing_count","historical_identity_verified")}))
    return 0 if result["passed_inventory_presence"] else 1


if __name__=="__main__":
    raise SystemExit(main())
