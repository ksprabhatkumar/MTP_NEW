"""Two-client CPU round-boundary recovery check on ideal training windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from experiments.t10_temporal.model import TemporalFactorial, optimizer_groups
from o2_features import features
from prepare_o3_clients import AUDIT, build
from summer_o3_federation import local_normalization_keys, weighted_state_average


def client_batches():
    clients = build()["folds"]["2"]["clients"]
    batches = {}
    for subject, count in zip(sorted(clients, key=int)[:2], (3, 5)):
        filename = clients[subject]["train_ideal"]["recordings"][0]
        with np.load(AUDIT.parent / (Path(filename).stem + ".npz")) as data:
            batches[subject] = (features(torch.from_numpy(data["x"][:count]), "mag_dot"),
                                torch.from_numpy(data["y"][:count]),
                                torch.from_numpy(data["availability"][:count]))
    # Diagnostic normalization uses only these eight optimization windows.
    x = torch.cat([batch[0] for batch in batches.values()])
    mean, std = x.mean((0, 1)), x.std((0, 1)).clamp_min(1e-6)
    return {s: (((x - mean) / std) * a[:, None, :, None], y, a)
            for s, (x, y, a) in batches.items()}


def advance(model, checkpoint, batches, local_keys):
    torch.set_rng_state(checkpoint["rng"])
    updates, counts, client_bn = [], [], {}
    for subject, (x, y, mask) in batches.items():
        model.load_state_dict({**checkpoint["server"], **checkpoint["bn"].get(subject, {})})
        model.train()
        optimizer = torch.optim.Adam(optimizer_groups(model), lr=1e-4, foreach=False)
        optimizer.zero_grad(set_to_none=True)
        logits, _ = model(x, mask)
        loss = cross_entropy(logits, y)
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        updates.append(state)
        counts.append(len(y))
        client_bn[subject] = {k: state[k] for k in local_keys}
    server = weighted_state_average(updates, counts, local_keys, checkpoint["server"])
    return dict(server=server, bn=client_bn, rng=torch.get_rng_state(), round=checkpoint["round"]+1)


def check(output):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    batches = client_batches()
    report = {}
    for method in ("fedavg", "fedbn"):
        torch.manual_seed(13)
        model = TemporalFactorial("none_clean", "ssm")
        local = local_normalization_keys(model) if method == "fedbn" else set()
        start = dict(server={k: v.clone() for k, v in model.state_dict().items()},
                     bn={}, round=0, rng=torch.get_rng_state())
        first = advance(model, start, batches, local)
        assert any(not torch.equal(first["server"][k], start["server"][k])
                   for k, _ in model.named_parameters() if k not in local)
        if local:
            assert all(torch.equal(first["server"][k], start["server"][k]) for k in local)
            a, b = first["bn"].values()
            assert any(not torch.equal(a[k], b[k]) for k in local)
        path = output / f"{method}_round1.pt"
        torch.save(first, path)
        continuous = advance(model, first, batches, local)
        resumed = advance(TemporalFactorial("none_clean", "ssm"),
                          torch.load(path, weights_only=True), batches, local)
        assert continuous["round"] == resumed["round"] == 2
        assert torch.equal(continuous["rng"], resumed["rng"])
        for k, tensor in continuous["server"].items():
            assert torch.isfinite(tensor).all() and torch.equal(tensor, resumed["server"][k]), k
        for subject in batches:
            for k in local:
                assert torch.equal(continuous["bn"][subject][k], resumed["bn"][subject][k]), k
        report[method] = dict(rounds=2, resume_exact=True, checkpoint=path.name)
    (output / "receipt.json").write_text(json.dumps(dict(passed=True, device="cpu",
        model="mag_dot/ssm/none_clean", client_windows={k:len(v[1]) for k,v in batches.items()},
        methods=report, scope="round-boundary diagnostic only", target_evaluated=False),
        indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    check(parser.parse_args().output)
