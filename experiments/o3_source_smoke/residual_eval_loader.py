"""Offline loader and paired scoring helpers for residual-arm evaluation.

The module never discovers data roots. Callers must pass an explicit cache
root and project root, which lets fixture tests prove they cannot fall back to
the workstation dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from o2_features import features

ARMS = ("local_repair", "graph_repair")
CONDITIONS = ("ideal", "self", "induced")
SUBJECTS = (2, 5, 15)
SEEDS = (13, 29, 47)
PART_KEYS = ("x", "a", "y", "subjects", "recordings", "scenarios", "window_starts")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _explicit_dir(value, name: str) -> Path:
    if value is None:
        raise ValueError(f"{name} must be supplied explicitly; no default data path is allowed")
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{name} is not a directory: {path}")
    return path


def load_saved_normalization(project_root, fold: int, arm: str, seed: int):
    """Read only the selected run's source manifest; never fit normalization."""
    root = _explicit_dir(project_root, "project_root")
    if arm not in ARMS or int(fold) not in SUBJECTS or int(seed) not in SEEDS:
        raise ValueError("unexpected fold, arm, or seed")
    path = (root / "results/o3_residual_fedavg_full_ws_r1" / arm /
            f"fold_{int(fold):02d}_seed_{int(seed)}" / "source_manifest.json").resolve()
    if not path.is_relative_to(root):
        raise ValueError("normalization manifest escaped project root")
    saved = _read_json(path)
    if (saved.get("fold"), saved.get("model", {}).get("arm"),
            saved.get("model", {}).get("representation"), saved.get("target_evaluations"),
            saved.get("heldout_test_npz_opened")) != (int(fold), arm, "mag_dot", 0, False):
        raise ValueError(f"source normalization manifest identity mismatch: {path}")
    norm=saved.get("normalization", {})
    if (norm.get("source"),norm.get("feature_mode"),int(norm.get("windows",-1))) != (
            "all source ideal training clients only","mag_dot",int(saved.get("counts",{}).get("train_windows",-2))):
        raise ValueError(f"normalization is not the persisted source-training mag_dot transform: {path}")
    mean = torch.as_tensor(saved["mean"], dtype=torch.float32)
    std = torch.as_tensor(saved["std"], dtype=torch.float32)
    if mean.shape != (1, 1, 9, 5) or std.shape != mean.shape:
        raise ValueError("saved mag_dot mean/std must have shape [1,1,9,5]")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("saved source normalization is nonfinite or nonpositive")
    return mean, std, saved


def _condition_spec(manifest: dict, subject: int, condition: str) -> dict:
    if int(subject) not in SUBJECTS or condition not in CONDITIONS:
        raise ValueError("unexpected held-out subject or placement condition")
    if manifest.get("target_data_accessed") is not False:
        raise ValueError("evaluation manifest does not preserve the target-closed gate")
    matches = [row for row in manifest.get("target_artifact_map", [])
               if row.get("heldout_subject") == int(subject) and row.get("condition") == condition]
    if len(matches) != 1:
        raise ValueError(f"expected one manifest entry for subject={subject}, condition={condition}")
    spec = matches[0]
    artifacts = spec.get("recordings")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("condition has no frozen recording allowlist")
    sources = [item.get("manifest_source") for item in artifacts]
    cache_paths = [item.get("cached_expected_path") for item in artifacts]
    if any(not isinstance(x, str) or not x for x in sources + cache_paths):
        raise ValueError("recording allowlist contains an empty path")
    if len(set(sources)) != len(sources) or len(set(cache_paths)) != len(cache_paths):
        raise ValueError("duplicate recording in frozen allowlist")
    for item in artifacts:
        src = Path(item["manifest_source"])
        rel = Path(item["cached_expected_path"])
        if src.name != src.as_posix() or src.suffix != ".log":
            raise ValueError(f"invalid recording allowlist entry: {src}")
        if condition in ("ideal", "self"):
            if src.name != f"subject{int(subject)}_{condition}.log":
                raise ValueError(f"recording does not match subject/condition allowlist: {src}")
        elif not (src.name.startswith(f"subject{int(subject)}_mutual") and
                  src.stem.removeprefix(f"subject{int(subject)}_mutual") in {"4", "5", "6", "7"}):
            raise ValueError(f"induced recording does not match subject allowlist: {src}")
        expected_cache = Path("dataset") / "workstation_o1" / f"{src.stem}.npz"
        if rel != expected_cache:
            raise ValueError(f"cache mapping differs from recording source: {src}")
    if int(spec.get("expected_windows", -1)) != sum(int(x["expected_windows"]) for x in artifacts):
        raise ValueError("condition-level expected count differs from recording counts")
    if int(spec["heldout_subject"]) == 15 and condition == "induced":
        if "subject15_mutual4.log" in sources:
            raise ValueError("subject 15 mutual4 is excluded by the frozen fold manifest")
    return spec


def load_condition(manifest: dict, subject: int, condition: str, cache_root,
                   mean: torch.Tensor, std: torch.Tensor) -> dict:
    """Load one manifested condition from an explicitly supplied cache root.

    Cached `starts` are authoritative. The loader preserves their gaps, which
    carry recording/window identity after original label-zero windows have
    already been removed during preprocessing.
    """
    cache = _explicit_dir(cache_root, "cache_root")
    spec = _condition_spec(manifest, subject, condition)
    stride=int(manifest.get("window_eligibility",{}).get("stride_samples",0))
    if stride!=25:
        raise ValueError("manifest must specify the frozen 25-sample window stride")
    mean = torch.as_tensor(mean, dtype=torch.float32)
    std = torch.as_tensor(std, dtype=torch.float32)
    if mean.shape != (1, 1, 9, 5) or std.shape != mean.shape:
        raise ValueError("saved mag_dot mean/std must have shape [1,1,9,5]")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("invalid saved source normalization")

    raw_parts=[]; label_parts=[]; mask_parts=[]; start_parts=[]; record_parts=[]
    for item in spec["recordings"]:
        path = cache / Path(item["cached_expected_path"]).name
        if not path.is_relative_to(cache):
            raise ValueError("cache artifact escaped explicit cache root")
        if not path.is_file():
            raise FileNotFoundError(f"manifested cached recording is missing: {path.name}")
        with np.load(path, allow_pickle=False) as z:
            required={"x", "y", "availability", "starts"}
            if not required.issubset(z.files):
                raise ValueError(f"{path.name}: cache arrays missing {sorted(required-set(z.files))}")
            raw=np.asarray(z["x"]); labels=np.asarray(z["y"]); available=np.asarray(z["availability"]); starts=np.asarray(z["starts"])
        n=int(item["expected_windows"])
        if len(labels)!=n or raw.shape!=(n,50,9,6) or available.shape!=(n,9) or starts.shape!=(n,):
            raise ValueError(f"{path.name}: shape/count differs from frozen manifest")
        if raw.dtype!=np.float32 or labels.dtype.kind not in "iu" or available.dtype!=np.bool_ or starts.dtype.kind not in "iu":
            raise ValueError(f"{path.name}: unexpected cache dtype")
        if not np.isfinite(raw).all() or not np.isin(labels,np.arange(33)).all():
            raise ValueError(f"{path.name}: nonfinite input or class ID outside 0..32")
        if not available.any(axis=1).all():
            raise ValueError(f"{path.name}: window with no available sensor")
        if len(np.unique(starts))!=n or (starts<0).any() or (np.diff(starts)<=0).any():
            raise ValueError(f"{path.name}: stored window starts are duplicate, negative, or not increasing")
        if (starts % stride != 0).any():
            raise ValueError(f"{path.name}: stored window starts are not stride-aligned")
        if np.any(raw * (~available[:,None,:,None]) != 0):
            raise ValueError(f"{path.name}: unavailable sensor values are not zero-masked")
        counts=np.bincount(labels.astype(np.int64),minlength=33)
        saved_counts=item.get("expected_class_counts")
        if not isinstance(saved_counts,dict) or not saved_counts:
            raise ValueError(f"{path.name}: missing saved class-count inventory")
        frozen={int(k):int(v) for k,v in saved_counts.items()}
        if any(int(counts[k])!=frozen.get(k,0) for k in range(33)):
            raise ValueError(f"{path.name}: class counts differ from saved audit metadata")
        raw_parts.append(torch.from_numpy(raw.copy()))
        label_parts.append(torch.from_numpy(labels.astype(np.int64,copy=True)))
        mask_parts.append(torch.from_numpy(available.copy()))
        start_parts.append(starts.astype(np.int64,copy=True))
        record_parts.append(np.full(n,item["manifest_source"],dtype="U64"))
    raw=torch.cat(raw_parts,dim=0); labels=torch.cat(label_parts); available=torch.cat(mask_parts)
    starts=np.concatenate(start_parts); recordings=np.concatenate(record_parts)
    if len(labels)!=int(spec["expected_windows"]):
        raise ValueError("concatenated condition count differs from frozen manifest")
    keys=[(int(subject),condition,str(rec),int(start)) for rec,start in zip(recordings,starts,strict=True)]
    if len(set(keys))!=len(keys):
        raise ValueError("duplicate subject/condition/recording/window key")
    encoded=features(raw,"mag_dot")
    x=((encoded-mean)/std)*available[:,None,:,None]
    if x.shape!=(len(labels),50,9,5) or not torch.isfinite(x).all():
        raise ValueError("normalized mag_dot tensor is invalid")
    return {"x":x.contiguous(),"a":available,"y":labels,
            "subjects":np.full(len(labels),int(subject),dtype=np.int64),
            "recordings":recordings,"scenarios":np.full(len(labels),condition,dtype="U16"),
            "window_starts":starts}


def _clone_part(part: dict) -> dict:
    return {key:(value.clone() if torch.is_tensor(value) else value.copy()) for key,value in part.items()}


def assert_paired_inputs(left: dict, right: dict) -> None:
    if set(left)!=set(PART_KEYS) or set(right)!=set(PART_KEYS) or set(left)!=set(right):
        raise ValueError("paired arm input keys differ")
    for key in PART_KEYS:
        a,b=left[key],right[key]
        same=torch.equal(a,b) if torch.is_tensor(a) and torch.is_tensor(b) else np.array_equal(a,b)
        if not same:
            raise ValueError(f"paired arm input mismatch: {key}")


def load_paired_condition(manifest: dict, project_root, cache_root,
                          subject: int, seed: int, condition: str) -> dict:
    """Build one common part and provide exact copies to both model arms."""
    norms={arm:load_saved_normalization(project_root,subject,arm,seed) for arm in ARMS}
    left_mean,left_std,_=norms["local_repair"]; right_mean,right_std,_=norms["graph_repair"]
    if not torch.equal(left_mean,right_mean) or not torch.equal(left_std,right_std):
        raise ValueError("saved source normalization differs between arms")
    part=load_condition(manifest,subject,condition,cache_root,left_mean,left_std)
    paired={arm:_clone_part(part) for arm in ARMS}
    assert_paired_inputs(paired["local_repair"],paired["graph_repair"])
    return paired


def fixed33_metrics(labels, predictions) -> dict:
    """Fixed class universe used by the existing O3 score reports."""
    from workstation_experiments import metric_values
    y=np.asarray(labels); p=np.asarray(predictions)
    if y.ndim!=1 or p.shape!=y.shape or len(y)==0:
        raise ValueError("labels/predictions must be nonempty matching vectors")
    if not np.isin(y,np.arange(33)).all() or not np.isin(p,np.arange(33)).all():
        raise ValueError("label or prediction outside fixed class IDs 0..32")
    result=metric_values(y.astype(np.int64,copy=False),p.astype(np.int64,copy=False),classes=list(range(33)))
    return {"windows":int(result["windows"]),"accuracy":float(result["accuracy"]),
            "macro_f1":float(result["macro_f1"]),"support":[int(x) for x in np.bincount(y,minlength=33)],
            "classes":list(range(33))}


def aggregate_equal_subject(rows, value_key: str, subjects=SUBJECTS, seeds=SEEDS) -> dict:
    """Average paired seed values within subject, then equally across subjects."""
    expected={(int(s),int(seed)) for s in subjects for seed in seeds}
    found={}
    for row in rows:
        key=(int(row["subject"]),int(row["seed"]))
        if key in found: raise ValueError(f"duplicate subject/seed aggregate row: {key}")
        value=float(row[value_key])
        if not np.isfinite(value): raise ValueError("nonfinite aggregate value")
        found[key]=value
    if set(found)!=expected:
        raise ValueError("aggregation needs exactly one value for every subject/seed")
    by_subject={str(s):float(np.mean([found[(int(s),int(seed))] for seed in seeds])) for s in subjects}
    return {"by_subject":by_subject,"equal_subject_mean":float(np.mean(list(by_subject.values()))),
            "independent_subjects":len(subjects),"seeds_per_subject":len(seeds)}
