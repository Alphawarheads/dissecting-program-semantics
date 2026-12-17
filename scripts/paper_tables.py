"""Regenerate paper summaries from released aggregate data. No inference."""
from pathlib import Path
import csv, itertools
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
tab = root / "tables"
def load(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
def read(name):
    return load("tables/" + name + ".csv")
def save(name, rows):
    with (tab / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def groups(rows,*keys):
    key=lambda r: tuple(r[k] for k in keys)
    for k,g in itertools.groupby(sorted(rows,key=key),key):
        yield k,list(g)
def med(rows,k,m=1):
    return round(median(float(r[k])*m for r in rows),7) if rows else None
def count(rows,k):
    return sum(r[k] in ("1","True","supported","correct_higher") for r in rows)
a=read("E1_by_problem")
b=read("E1_robustness")
h=read("H5_within")
sel=[r for r in a if r["retained"]==r["eligible_row"]=="True"]
assert len(a)==5320 and len(sel)==1202 and sum(int(r["pairs"]) for r in sel)==16590
coverage=[]
for (model,),rows in list(groups(a,"model"))+[(("Overall",),a)]:
    keep=lambda r:model=="Overall" or r["model"]==model
    x=list(filter(keep,sel))
    y=[r for r in b if keep(r) and int(r["questions"])>=20]
    z=list(filter(keep,h))
    n=sum(int(r["predictions"]) for r in rows)
    coverage.append(dict(model=model,generated=n,pass_pct=round(100*sum(int(r["passed"]) for r in rows)/n,4),
        eligible_rows=len(y),distinct_ids=len(set(r["id"] for r in x)),cells=len(x),pairs=sum(int(r["pairs"]) for r in x),
        same_gain_pp=med(y,"matched_delta",100),D_pp=med(y,"correct_minus_error",100),D_supported=count(y,"correct_error_assessment"),
        within_tests=len(z),supported=count(z,"support"),median_cos=med(z,"delta_cos")))
save("paper_coverage",coverage)
y=[r for r in b if int(r["questions"])>=20]
out=[r for r in read("E1_outcomes") if int(r["questions"])>=20]
checks=[]
for label,rows,k,flag in [
    ("raw",y,"raw_delta",None),("unique",y,"dedup_delta",None),("matched",y,"matched_delta","same_question_assessment"),
    ("pass_minus_fail",y,"correct_minus_error","correct_error_assessment"),("same_outcome_minus_mixed",out,"within_outcome_minus_mixed","supported_separation"),
    ("across_ID_pass_minus_fail",[r for r in read("E21_across_IDs") if int(r["n"])>=20],"gap","support_gap")]:
    checks.append(dict(contrast=label,n=len(rows),positive=sum(float(r[k])>0 for r in rows),median_pp=med(rows,k,100),supported=count(rows,flag) if flag else None))
save("paper_robustness",checks)
cross=read("H5_cross")
summary=[]
for name,rows in [("all",cross),("within_Qwen",[r for r in cross if all(r[k].startswith("qwen") for k in ("A","B"))]),
                  ("Qwen_LFM2",[r for r in cross if any(r[k].startswith("lfm") for k in ("A","B"))])]:
    for (d,c),g in groups(rows,"depth","condition"):
        summary.append(dict(group=name,depth_pct=d,condition=c,cohorts=len(g),raw=med(g,"raw"),adjusted=med(g,"cka"),supported=count(g,"support")))
save("paper_geometry",summary)
save("paper_layers",[dict(model=m,language=l,ids=g[0]["n"],blocks=len(g),supported=count(g,"support"),median_cos=med(g,"delta_cos"),
    first_supported=min([int(r["layer"]) for r in g if r["support"]=="1"],default=None))
    for (m,l),g in groups(h,"model","language")])
w=[r for r in read("E25") if int(r["n"])>=20]
save("paper_wording",[dict(cohort=c,model=m,outcome=o,comparisons=len(g),min_ids=min(int(r["n"]) for r in g),max_ids=max(int(r["n"]) for r in g),
    ID_pp=med(g,"problem",100),excluding_equal_pp=med(g,"problem_no_equal_code",100),opening_pp=med(g,"prompt",100),supported=count(g,"support"))
    for (c,m,o),g in groups(w,"cohort","model","outcome")])
v=load("course_sources/reference_checks.csv")
assert len(v)==368 and all(r["status"]=="PASS" for r in v) and len({r["slug"] for r in v})==23
src=load("course_sources/manifest.csv")
ev=[r for r in src if r["evaluable"]=="1"]
assert len(src)==9420 and len(ev)==6917 and len({r["family"] for r in ev})==5299
for row in ev:
    row["language"]={"java":"Java","python":"Python"}.get(row["language"],row["language"])
for key in ["language","source"]:
    save("paper_index_"+key,[{key:k,"entries":len(g),"families":len(set(r["family"] for r in g)),
        "families_with_local_evidence":len({r["family"] for r in g if r["local_tests"]=="1"}),
        "rated_entries":sum(bool(r["original_difficulty"]) for r in g)} for (k,),g in groups(ev,key)])
langs=["python","cpp","java","haskell","javascript","go","rust"]
ticks=["Py","C++","Java","Hs","JS","Go","Rust"]
data=[r for r in read("E22_cross_language") if int(r["n"])>=20]
assert len(data)==34
pairs=[]
for l,r in itertools.combinations(langs,2):
    g=[x for x in data if {x["left"],x["right"]}=={l,r}]
    pairs.append(dict(left=l,right=r,models=len(g),**{c+"_pp":med(g,"delta_"+c,100) for c in ("CC","EE","CE")}))
assert sum(x["models"] for x in pairs)==34
save("paper_language_pairs",pairs)
plt.rcParams.update({"font.size":9,"pdf.fonttype":42})
assert min(x[c+"_pp"] for x in pairs if x["models"] for c in ["CC","EE"])>=0
fig,axes=plt.subplots(1,2,figsize=(8.6,4.05),layout="constrained")
limit=max(abs(x[c+"_pp"]) for x in pairs if x["models"] for c in ["CC","EE"])
for ax,c,title in zip(axes,["CC","EE"],["Passing pairs (CC)","Failing pairs (EE)"]):
    arr=np.full((7,7),np.nan)
    for x in pairs:
        i,j=langs.index(x["left"]),langs.index(x["right"])
        if x["models"]:
            f=x[c+"_pp"]
            arr[i,j]=arr[j,i]=f
            for u,vv in [(i,j),(j,i)]:
                ax.text(vv,u,f"{f:+.2f}\n({x['models']})",ha="center",va="center",fontsize=8.4,color="white" if abs(f)>.62*limit else "#102338")
        else:
            for u,vv in [(i,j),(j,i)]:
                ax.text(vv,u,"NA",ha="center",va="center",color="#697683",fontsize=8)
    im=ax.imshow(arr,vmin=0,vmax=limit,cmap=plt.get_cmap("Blues").with_extremes(bad="#e8ebef"))
    ax.set(xticks=range(7),yticks=range(7),xticklabels=ticks,yticklabels=ticks)
    ax.set_title(title,fontweight="bold",pad=9)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(8)-.5,minor=True)
    ax.set_yticks(np.arange(8)-.5,minor=True)
    ax.grid(which="minor",color="white",linewidth=1)
    ax.tick_params(which="minor",length=0)
    for spine in ax.spines.values():spine.set_visible(False)
fig.colorbar(im,ax=axes,shrink=.79,label="Same-ID gain (pp)")
for ext in ["pdf","png"]:
    fig.savefig(root/"figures"/("language_pairs."+ext),dpi=280,bbox_inches="tight")
tasks=[x for x in read("E24_outcomes") if x["task"]!="T1"]
results=[]
for (model,policy,task),g in groups(tasks,"model","policy","task"):
    n=sum(int(r["correct"])+int(r["incorrect"]) for r in g)
    assert n==877
    ok=sum(int(r["correct"]) for r in g)
    results.append(dict(model=model,policy=policy,task=task,n=n,correct=ok,accuracy_pct=round(100*ok/n,4),uniform_pct={"T3":25,"T4":25,"T5":50}.get(task)))
save("paper_tasks",results)
audit=[]
for k,rows in [("all",src),("grading_signal",ev),("conditional",[x for x in ev if x["eligible"]=="1"]),("local",[x for x in ev if x["local_tests"]=="1"]),("canonical3",[x for x in ev if x["canonical3"]=="1"])]:
    audit.append(dict(stage=k,entries=len(rows),families=len(set(r["family"] for r in rows))))
audit.append(dict(stage="reference",entries=len(v),families=len(set(r["slug"] for r in v))))
save("paper_inventory",audit)
