"""Reassemble the source-only matrix exclusively from existing receipts and summaries."""
import json
from pathlib import Path

from .magnitude_raw_local_matrix import (
    OUTPUT, ROOT, _final_summary, _matrix_jobs, job_id, read,
)


def require(condition, context):
    if not condition:
        raise ValueError(f"Matrix recovery check failed: {context}")


def recover():
    _, jobs = _matrix_jobs()
    prior = read(OUTPUT / "reuse_inventory.json")
    rows = prior["prior_cells"]
    require(prior["passed"] and len(rows) == 63, "reuse inventory")
    new = []
    audit_paths = {}
    for job in jobs:
        name = job_id(job)
        folder = OUTPUT / "jobs" / name
        receipt = folder / "independent_audit.json"
        audit = read(receipt)
        completion = read(folder / "job_completion.json")
        row = read(folder / "job_summary.json")
        require(row["audit"] == audit and job_id(row) == name == audit["job_id"]
                and completion["job_id"] == name and completion["audit_passed"]
                and completion["target_evaluations"] == 0, name)
        require(audit["checkpoint_scheduler_steps"] == [31]
                and audit["best_checkpoint_count"] == audit["latest_checkpoint_count"]
                == (15 if job["method"] == "local_only" else 1), name)
        new.append(row)
        audit_paths[name] = receipt
    for row in rows:
        require(job_id(row) == row["job_id"], row["job_id"])
        audit_paths[row["job_id"]] = ROOT / row["audit_path"]
    require(len(audit_paths) == 108, "distinct job IDs")
    for name, path in audit_paths.items():
        receipt = read(path)
        require(receipt["passed"] and receipt["target_evaluations"] == 0, name)
    status = read(OUTPUT / "status.json")
    require(status["completed_rounds"] == 1395 and
            set(status["completed_job_ids"]) == {row["job_id"] for row in new}, "round totals")
    summary = _final_summary(new, rows, read(OUTPUT / "source_contract/receipt.json"))
    summary["audit_paths_by_job"] = {k: str(v.relative_to(ROOT)) for k,v in audit_paths.items()}
    dest = OUTPUT.parent / "o3_magnitude_raw_local_summary_r2"
    dest.mkdir(exist_ok=False)
    tmp = dest / "matrix_summary.tmp"
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, allow_nan=False)
    tmp.rename(dest / "matrix_summary.json")
    print(dest)


if __name__ == "__main__":
    recover()
