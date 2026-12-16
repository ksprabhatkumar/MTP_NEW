"""Summarize T13 source curves and verify selection without opening target outputs."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path


def review(root, output):
    expected = product(("raw", "mag_dot"), ("deepconvlstm", "dynamicwhar", "decomposewhar"),
                       (2, 5, 15), (13, 29, 47))
    rows = []
    for rep, model, subject, seed in expected:
        job = root / f"{rep}__{model}__subject_{subject}__seed_{seed}"
        history = [json.loads(line) for line in (job / "epochs.jsonl").read_text().splitlines()]
        result = json.loads((job / "result.json").read_text())
        assert [r["epoch"] for r in history] == list(range(1, 32)), job
        best = max(history, key=lambda r: r["val_ideal"]["macro_f1"])
        assert best["epoch"] == result["best_epoch"], job
        for row in history:
            rows.append(dict(representation=rep, model=model, subject=subject, seed=seed,
                             epoch=row["epoch"], train_ce=row["train_loss"],
                             val_ideal_f1=row["val_ideal"]["macro_f1"],
                             val_self_f1=row["val_self"]["macro_f1"],
                             selected=row["epoch"] == best["epoch"]))
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.jobs, args.output)
