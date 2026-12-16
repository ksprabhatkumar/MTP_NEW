"""Read-only source-data checks for current-model federation and vector scaling."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.t10_temporal.model import TemporalFactorial
from o2_features import features, random_rotations, rotate_raw
from prepare_o3_clients import build
from summer_o3_federation import (apply_local_state, local_normalization_keys,
                                  round_communication_bytes, weighted_state_average)


def source_statistics(cache, manifest):
    # Accumulate sufficient statistics at each client. No raw windows need to
    # be exchanged to compute the fold's RMS normalization.
    stats = {}
    for subject, client in manifest.items():
        sums = torch.zeros(9, 2, dtype=torch.float64)
        counts = torch.zeros(9, dtype=torch.int64)
        windows = 0
        for recording in client["train_ideal"]["recordings"]:
            with np.load(cache / (Path(recording).stem + ".npz")) as archive:
                raw = torch.from_numpy(archive["x"])
                mask = torch.from_numpy(archive["availability"])
                vectors = raw.double().unflatten(-1, (2, 3))
                sums += (vectors.square().sum(-1) * mask[:, None, :, None]).sum((0, 1))
                counts += mask.sum(0) * raw.shape[1] * 3
                windows += len(raw)
        assert windows == client["train_ideal"]["windows"]
        stats[subject] = sums, counts
    return stats


def check():
    torch.set_num_threads(2)
    torch.manual_seed(13)
    cache = Path(__file__).resolve().parents[2] / "dataset/workstation_o1"
    folds = build()["folds"]
    model = TemporalFactorial("none_clean", "ssm").eval()
    local = local_normalization_keys(model)
    state = model.state_dict()
    report = {}
    for test, fold in folds.items():
        clients = fold["clients"]
        assert len(clients) == 15
        assert not {test, str(fold["validation_subject"])}.intersection(clients)
        stats = source_statistics(cache, clients)
        denom = sum(c for _, c in stats.values())
        assert (denom > 0).all()
        rms = (sum(s for s, _ in stats.values()) / denom[:, None]).sqrt()
        assert torch.isfinite(rms).all() and (rms > 0).all()
        names = next(iter(clients.values()))["train_ideal"]["recordings"]
        with np.load(cache / (Path(names[0]).stem + ".npz")) as archive:
            raw = torch.from_numpy(archive["x"][:4]).double()
            mask = torch.from_numpy(archive["availability"][:4])
        # Independent proper rotations per IMU, shared across axes of both modalities.
        rotation = random_rotations(len(raw), 9, "cpu").double()
        scales = rms.repeat_interleave(3, dim=-1)
        torch.testing.assert_close(rotate_raw(raw / scales, rotation),
                                   rotate_raw(raw, rotation) / scales, atol=1e-10, rtol=1e-10)
        # Identity aggregation at broadcast, including local BN. Tests plumbing
        # on real source input, not optimization, adaptation or accuracy.
        counts = [client["train_ideal"]["windows"] for client in clients.values()]
        shared = weighted_state_average([state] * len(counts), counts, local, state)
        restored = apply_local_state(shared, state, local)
        x = features(raw.float(), "mag_dot")
        with torch.no_grad():
            original = model(x, mask)[0]
            model.load_state_dict(restored)
            recovered = model(x, mask)[0]
        assert original.shape == (4, 33) and torch.isfinite(original).all()
        torch.testing.assert_close(original, recovered, rtol=0, atol=1e-6)
        report[test] = dict(validation_subject=fold["validation_subject"],
                            clients=len(counts), windows=sum(counts),
                            raw_vector_rms=rms.tolist(), probe_recording=names[0],
                            identity_max_abs=float((original-recovered).abs().max()),
                            fedavg_model_bytes=round_communication_bytes(state, len(counts)),
                            fedbn_shared_model_bytes=round_communication_bytes(state, len(counts), local))
    return dict(passed=True, scope="CPU source-only feasibility; no optimizer steps",
                local_bn_keys=sorted(local), folds=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    path = parser.parse_args().output
    result = check()
    with path.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
