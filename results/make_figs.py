import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT="Website/website-template/team-specific/resources/images/"
c=pd.read_csv("data/curves.csv"); f=pd.read_csv("data/final_eval.csv")
COL={"ppo":"#8a8f98","idaac":"#2563a8","ours":"#d9822b"}
LAB={"ppo":"PPO","idaac":"IDAAC","ours":"IDAAC + crop (critic only)"}
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.25})
GAMES=["coinrun","starpilot","maze","jumper"]; NAME={"coinrun":"CoinRun","starpilot":"StarPilot","maze":"Maze","jumper":"Jumper"}
def curve(m,g,split):
    d=c[(c.method==m)&(c.game==g)&(c.split==split)&(c.step<=10_000_000)]
    p=d.pivot_table(index="step",columns="run",values="return")
    return p.index.values/1e6,p.mean(axis=1).values,p.std(axis=1).values if p.shape[1]>1 else None,p.shape[1]
# Fig A: test curves
fig,ax=plt.subplots(2,2,figsize=(10,6.4))
for a,g in zip(ax.flat,GAMES):
    for m in ["ppo","idaac","ours"]:
        x,y,s,n=curve(m,g,"test")
        a.plot(x,y,color=COL[m],lw=1.8,label=LAB[m])
        if s is not None: a.fill_between(x,y-s,y+s,color=COL[m],alpha=.15)
    a.set_title(f"{NAME[g]} ({'3 seeds' if g=='starpilot' else 'seed 0'})",fontsize=11); a.set_xlabel("Environment steps (M)"); a.set_ylabel("Test return")
ax[0,0].legend(frameon=False,fontsize=8,loc="lower right")
fig.suptitle("Test return on unseen levels (periodic evaluation, first 10M steps)",fontsize=12)
fig.tight_layout(); fig.savefig(OUT+"results_test_curves.png",dpi=160); plt.close()
# Fig B: train vs test, StarPilot
fig,ax=plt.subplots(1,3,figsize=(11,3.4),sharey=True)
for a,m in zip(ax,["ppo","idaac","ours"]):
    for sp,ls in [("train","--"),("test","-")]:
        x,y,s,n=curve(m,"starpilot",sp); a.plot(x,y,ls=ls,color=COL[m],lw=1.8,label=sp)
        if s is not None: a.fill_between(x,y-s,y+s,color=COL[m],alpha=.12)
    a.set_title(LAB[m],fontsize=10); a.set_xlabel("Environment steps (M)"); a.legend(frameon=False,fontsize=8)
ax[0].set_ylabel("Return (mean over 3 seeds)")
fig.suptitle("StarPilot: train vs. test return",fontsize=12); fig.tight_layout(); fig.savefig(OUT+"results_train_vs_test_starpilot.png",dpi=160); plt.close()
# Fig C: gap bars
fig,ax=plt.subplots(1,4,figsize=(11,3.3))
for a,g in zip(ax,GAMES):
    d=f[f.game==g]
    for i,m in enumerate(["ppo","idaac","ours"]):
        v=d[d.method==m].gap.values
        a.bar(i,v.mean(),color=COL[m],yerr=v.std(ddof=1) if len(v)>1 else None,capsize=3,width=.65)
        if len(v)>1: a.scatter([i]*len(v),v,color="k",s=10,zorder=3)
    a.axhline(0,color="k",lw=.8); a.set_xticks([0,1,2]); a.set_xticklabels([f"{n}\n{d[d.method==m].gap.mean():.2f}" for n,m in zip(["PPO","IDAAC","Ours"],["ppo","idaac","ours"])],fontsize=8); a.set_title(NAME[g],fontsize=10)
ax[0].set_ylabel("Gap = train - test")
fig.suptitle("Final generalization gap (lower is better; dots are individual seeds)",fontsize=11); fig.tight_layout(); fig.savefig(OUT+"results_gap.png",dpi=160); plt.close()
# Fig D: StarPilot variants per seed (numbers from the project summary)
V=[("IDAAC",[18.5,20.3,15.6],"idaac"),("IDAAC + crop both",[20.7,21.9,21.2],"ours"),("IDAAC + crop actor",[27.6,24.0,20.7],"ours"),("IDAAC + crop critic",[31.5,19.4,20.7],"ours"),
   ("PPO",[22.5,19.1,25.0],"ppo"),("PPO + crop",[29.2,28.3,19.7],"ppo")]
fig,a=plt.subplots(figsize=(8.5,3.8))
for i,(n,v,k) in enumerate(V):
    a.bar(i,np.mean(v),color=COL[k],alpha=.55,width=.6); a.scatter([i]*3,v,color="k",s=14,zorder=3); a.text(i,np.mean(v)+0.9,f"{np.mean(v):.1f}",ha="center",fontsize=8)
a.axhline(12.7,color="#b33",ls=":",lw=1); a.text(5.45,13.2,"pooling 4x4 (1 seed): 12.7",ha="right",fontsize=8,color="#b33")
a.set_xticks(range(len(V))); a.set_xticklabels([v[0] for v in V],rotation=20,ha="right",fontsize=8); a.set_ylabel("Test return (10M steps)")
a.set_title("StarPilot: final test return, 3 seeds (bars = mean, dots = seeds)",fontsize=11); fig.tight_layout(); fig.savefig(OUT+"results_starpilot_variants.png",dpi=160); plt.close()
# numbers
RANGE={"coinrun":(5,10),"starpilot":(2.5,64),"maze":(5,10)}
for m in ["ppo","idaac","ours"]:
    n=[]
    for g,(lo,hi) in RANGE.items():
        t=f[(f.method==m)&(f.game==g)].test_return.mean(); n.append((t-lo)/(hi-lo))
    print(m,[round(x,3) for x in n],round(np.mean(n),3))
print(f.groupby(["game","method"])[["train_return","val_return","test_return","gap"]].agg(["mean","std"]).round(2).to_string())
