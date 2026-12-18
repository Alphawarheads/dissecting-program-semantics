"""Reproduce the December 18 extension from the released summary tables."""
from pathlib import Path
from collections import Counter
from statistics import median
import csv

root = Path(__file__).resolve().parents[1] / "tables" / "nine"
def read(name):
    with (root / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert not any(r["model"].lower().startswith("opt") for r in rows)
    return rows

def verify_bh(rows, keys):
    tests = sorted((float(r["p"+k] or 1), i, k) for i,r in enumerate(rows) for k in keys)
    q = 1
    for rank,(p,i,k) in reversed(list(enumerate(tests,1))):
        q = min(q, p*len(tests)/rank)
        r = rows[i]
        if r["p"+k]:
            assert abs(q-float(r["q"+k])) < 1e-8

a = read("E1_language")
b = read("E1_problem")
assert len({(r["model"],r["language"],r["problem_id"]) for r in b}) == len(b) == 9576
assert len(a)==63 and all(int(r["generated"])==100 and int(r["pending"])==0 for r in b)
for r in a:
    group=[x for x in b if (x["model"],x["language"])==(r["model"],r["language"])]
    assert len(group)==152 and sum(int(x["correct"]) for x in group)==int(r["correct"])
out=[]
for m in sorted(set(r["model"] for r in a)):
    rows=[r for r in a if r["model"]==m]
    eligible=[r for r in rows if int(r["matched_ids"])>=20]
    def pp(k):
        return round(100*median(float(r[k]) for r in eligible),2) if eligible else ""
    out.append(dict(model=m,attempts=106400,passes=sum(int(r["correct"]) for r in rows),
        eligible=len(eligible),gain_pp=pp("matched_delta"),pass_gap_pp=pp("correct_minus_error"),
        gain_supported=sum(r["same_question_assessment"]=="supported" for r in eligible),
        pass_higher=sum(r["correct_error_assessment"]=="correct_higher" for r in eligible)))
with (root/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(out)
print({k:sum(r[k] for r in out) for k in ("attempts","passes","eligible","gain_supported","pass_higher")})
for name in ("E21","E22","E23","E24_contrasts"):
    rows=read(name)
    for policy in sorted({r.get("policy","") for r in rows}):
        group=[r for r in rows if r.get("policy","")==policy]
        families=[[""]] if policy else [["_gap"]]
        if name in ("E22","E23"):
            families.append(["_CC","_EE","_CE"])
        if name=="E22":
            families.append(["_length_CC","_length_EE"])
        for keys in families:
            verify_bh(group,keys)
        eligible=[r for r in group if int(r["n"])>=20 and r.get("eligible","True")=="True"]
        print(name,policy,len(eligible),Counter(k for r in eligible for k,v in r.items() if k.startswith("support") and v=="True"))
print("E25",Counter(r["support"] for r in read("E25") if r["cohort"]=="common4" and int(r["n"])>=20))
