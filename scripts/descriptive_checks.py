"""Recompute descriptive manuscript checks from archived cell summaries, without inference."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1] / "tables"


def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sensitivity():
    # Freeze the original eligible groups. Raise only the per-cell pair threshold.
    eligible = {(r["model"], r["language"]) for r in read("nine/units/comparison.csv")
                if r["kind"] == "MLP" and r["eligible"] == "True"}
    cells = [r for r in read("nine/units/cells.csv")
             if r["kind"] == "MLP" and (r["model"], r["language"]) in eligible]
    assert len(eligible) == 38 and len(cells) == 2142
    assert len({(r["model"], r["language"], r["problem"]) for r in cells}) == len(cells)
    for threshold in (5, 10, 15, 20):
        by_id = defaultdict(list)
        for r in cells:
            if int(r["pairs"]) >= threshold:
                by_id[r["problem"]].append(100 * float(r["D"]))
        values = [mean(v) for v in by_id.values()]
        yield threshold, len(values), mean(values), 100 * mean(x > 0 for x in values)


def ablation():
    arms = {}
    for i in range(9):
        for r in read(f"exploration/budget100/{i}/cells.csv"):
            if r["split"] == "held" and r["method"] in ("logits_only", "frozen114"):
                key = (r["model"], r["problem"], r["language"])
                arm = arms.setdefault(r["method"], {})
                assert key not in arm
                arm[key] = r
    a, b = arms["logits_only"], arms["frozen114"]
    assert a.keys() == b.keys() and len(a) == 9 * 7 * 32
    for field in ("selected", "changed", "compiled", "correct", "p50", "p100"):
        # Count discrepancies in totals only. Equal totals may conceal different edits.
        yield field, len(a), 100 * mean(int(a[k][field]) != int(b[k][field]) for k in a)


def languages():
    rows = [r for r in read("steering/full_cells.csv") if r["dataset"] == "MBPP"]
    rows += [r for r in read("steering/cells.csv") if r["dataset"] == "mb"]
    assert len({(r["model"], r["problem"], r["lang"]) for r in rows}) == len(rows) == 1728
    for lang in sorted({r["lang"] for r in rows}) + ["excluding_java", "all"]:
        group = [r for r in rows if lang == "all" or r["lang"] == lang
                 or (lang == "excluding_java" and r["lang"] != "java")]
        assert len(group) == 288 * {"all": 6, "excluding_java": 5}.get(lang, 1)
        base, steer = [100 * mean(int(r[k]) for r in group) for k in ("plain", "matched")]
        yield lang, len(group), base, steer, steer - base


if __name__ == "__main__":
    for name, header, data in (
        ("mlp_thresholds", "min_pairs,problems,mean_D_pp,positive_pct", sensitivity()),
        ("held_ablation", "field,cells,different_pct", ablation()),
        ("mbpp_languages", "language,cells,ordinary_pct,steering_pct,delta_pp", languages()),
    ):
        target = root / "checks" / (name + ".csv")
        target.parent.mkdir(exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            for row in data:
                writer.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in row])
        print(target.read_text())
