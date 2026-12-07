import os, re, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

STAGE, OUT = sys.argv[1], sys.argv[2]
FIGS = sys.argv[3] if len(sys.argv) > 3 else OUT
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIGS, exist_ok=True)
LABELS=["Time","SpaceNew","ObjectNew","CharacterNew","Cause","Goal"]; STORIES=["A","B","C","D"]
data=pd.read_csv(os.path.join(STAGE,"zacks_data.txt"),sep="\t")
data["Text"]=data["Text"].fillna("").astype(str); data["clean_text"]=data["Text"].str.strip()
data["starts_sentence"]=data.groupby("Story")["PuncTBin"].shift(1).fillna(1).astype(int)
groups=data["Story"].to_numpy()
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebook_cells.py")).read().split("# %% ")
ns=dict(re=re,np=np,pd=pd,data=data,LABELS=LABELS,STORIES=STORIES,groups=groups,
        display=lambda *a,**k:None,Markdown=lambda x:x)
pd.DataFrame.style=property(lambda self: type("S",(),{"format":lambda s,*a,**k:s})())
exec(compile("\n".join(src[1].splitlines()[1:]),"c1","exec"),ns)
SD=ns["STRUCT_DF"]

def ridge_loso(X,y,lam=10.0):
    Xa=np.c_[X,np.ones(len(X))]; out=np.empty(len(y))
    for s in STORIES:
        tr,te=groups!=s,groups==s; A=Xa[tr]
        G=A.T@A+lam*np.eye(A.shape[1]); G[-1,-1]-=lam
        out[te]=Xa[te]@np.linalg.solve(G,A.T@y[tr])
    return out

probe={}
for f,tag in [("distilroberta_w0_correct_orig.npz","encoder alone (w=0)"),
              ("distilroberta_w3_correct_orig.npz","encoder + 3 clauses (w=3)")]:
    E=np.load(os.path.join(STAGE,f))["cur"].astype(np.float64); E=(E-E.mean(0))/(E.std(0)+1e-8)
    probe[tag]=[roc_auc_score(SD[c],ridge_loso(E,SD[c].to_numpy(float))) for c in SD.columns]
P=pd.DataFrame(probe,index=SD.columns); P.insert(0,"clause rate",SD.mean())
TRANS={"subj_changed","subj_pron_to_name","subj_name_to_pron","subj_dropped"}
P["describes"]=["previous clause / transition" if (c in TRANS or c.startswith("prev_")) else "current clause" for c in SD.columns]
P=P.sort_values("encoder + 3 clauses (w=3)"); P.round(3).to_csv(os.path.join(OUT,"encoder_redundancy_probe.csv"))

lift=pd.DataFrame({l:[data.loc[SD[c]==1,l].mean()/data[l].mean() for c in SD.columns] for l in LABELS},index=SD.columns)
lift.insert(0,"clause rate",SD.mean()); lift.round(2).to_csv(os.path.join(OUT,"structural_feature_lift.csv"))

col="encoder + 3 clauses (w=3)"
colors=["#2a78d6" if d=="current clause" else "#eb6834" for d in P["describes"]]
fig,ax=plt.subplots(figsize=(8.2,5.0))
fig.patch.set_facecolor("#fcfcfb"); ax.set_facecolor("#fcfcfb")
ax.barh(range(len(P)),P[col],color=colors,height=.68)
ax.axvline(.5,color="#898781",lw=1,ls="--")
ax.set_yticks(range(len(P))); ax.set_yticklabels(P.index,fontsize=9)
ax.set_xlim(.4,1.0); ax.set_xlabel("AUC of a ridge probe predicting the feature from the frozen embedding")
ax.set_title("What the frozen encoder already knows\n1.0 = fully redundant, 0.5 (dashed) = invisible to it",fontsize=11,loc="left")
for sp in ("top","right"): ax.spines[sp].set_visible(False)
ax.legend(handles=[Patch(color="#2a78d6",label="describes the current clause"),
                   Patch(color="#eb6834",label="describes the previous clause or the transition")],
          loc="lower right",frameon=False,fontsize=9)
fig.text(.01,-.02,"Leave-one-story-out. No labels used at any point.",fontsize=8,color="#52514e")
fig.tight_layout(); fig.savefig(os.path.join(FIGS, "encoder_redundancy_probe.png"),dpi=200,bbox_inches="tight",facecolor="#fcfcfb")
print(P.round(3).to_string())
