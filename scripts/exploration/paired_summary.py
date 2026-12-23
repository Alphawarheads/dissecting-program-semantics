"""Reconstruct the paired decoding study from the published cell counts."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "tables/exploration"
ARMS = ["baseline", "logits_only", "frozen114"]
SPLIT = {str(p): ("held" if s == "test" else s)
         for s, ids in json.loads((HERE / "split.json").read_text()).items() for p in ids}


def load(folder, budget):
    data = {}
    metrics = ["correct", "compiled"] + [f"p{k}" for k in range(25, budget+1, 25)]
    for i in range(9):
        with (ROOT / folder / str(i) / "cells.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3192 and len({r["model"] for r in rows}) == 1
        for r in rows:
            key = (r["problem"], r["model"], r["language"], r["method"])
            assert key not in data and r["split"] == SPLIT[key[0]]
            v = list(map(int, (r[m] for m in metrics)))
            assert 0 <= v[0] <= v[1] <= budget
            assert 0 <= v[2] and v[2:] == sorted(v[2:]) and v[-1] == int(v[0] > 0)
            data[key] = v
    ids, models, langs = [sorted(set(k[j] for k in data)) for j in range(3)]
    assert (len(ids), len(models), len(langs)) == (152, 9, 7)
    a = np.array([[[[data[p,m,l,t] for t in ARMS] for l in langs]
                   for m in models] for p in ids])
    assert (a[..., 2] == a[..., :1, 2]).all()
    return ids, models, langs, a, metrics


def main():
    ids, models, langs, a, metrics = load("budget100", 100)
    i2, m2, l2, b, _ = load("full114", 50)
    assert (ids, models, langs) == (i2, m2, l2)
    np.testing.assert_array_equal(a[..., 2:4], b[..., 2:4])
    assert (a[..., :2] >= b[..., :2]).all()
    rng = np.random.default_rng(114)
    with (ROOT / "paired_summary.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow("split,model,cells,arm,reference,metric,total,ref_total,rate_pct,ref_pct,delta_pp,lo_pp,hi_pp,gained,lost".split(","))
        for split in ["all", "held", "dev", "train"]:
            x = a[[split in ("all", SPLIT[i]) for i in ids]]
            n = len(x)
            weights = rng.multinomial(n, np.full(n, 1/n), size=10000)
            for j, model in enumerate(models + ["all"]):
                z = x if model == "all" else x[:, j:j+1]
                cells = z.size // (3 * len(metrics))
                den = cells * np.array([100, 100, 1, 1, 1, 1])
                for t, u in [(1,0), (2,0), (2,1)]:
                    y, r = z[..., t, :], z[..., u, :]
                    d = y-r
                    totals, refs = (v.sum((0,1,2)) for v in (y,r))
                    diff = d.sum((1,2))
                    ci = np.percentile(weights @ diff * 100 / den, [2.5,97.5], axis=0)
                    for k, metric in enumerate(metrics):
                        rates = [100*v[k]/den[k] for v in (totals,refs,totals-refs)]
                        changes = [(d[...,k]==s).sum() for s in (1,-1)] if k>=2 else ["",""]
                        out.writerow([split,model,cells,ARMS[t],ARMS[u],metric,totals[k],refs[k],
                                      *[f"{v:.6f}" for v in rates + list(ci[:,k])],*changes])


if __name__ == "__main__":
    main()
