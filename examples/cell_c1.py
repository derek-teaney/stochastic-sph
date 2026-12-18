# cell_c1.py — docs/cell_frame.tex, C1: the stationary spreads of test/testquads_boost.jl (campaign_cell_c1b.txt) for
# the present sets and the cell frame chosen at the turn or at the step, averaged over the seeds.
# Run: python3 examples/cell_c1.py <summary.txt> <out.png>; the summary from the slurm logs (the '== <run>' lines
# and the 'var E' lines of each, as collected in nersc/LOG.md 2026-12-17).
import re,statistics as st,sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
cur=None; d={}
for l in open(sys.argv[1]):
    if l.startswith("=="):
        m=re.match(r"== c1b_(\w+)_v([0-9.]+)_s\d+",l); cur=(m[1],m[2]); continue
    m=re.match(r"\s+s_a ≈ (\d+), ([a-z ]+?)\s*: var E ([0-9.]+)\(\s*\d+\) var m_x ([0-9.]+)\(\s*\d+\) var m_y ([0-9.]+)",l)
    if m: d.setdefault(cur+(m[1],m[2]),[]).append([float(m[i]) for i in (3,4,5)])
cats=[("bath alone",0,"bath: E"),("bath alone",1,"bath: m_x"),("bath alone",2,"bath: m_y"),
      ("both",0,"both: E"),("both",1,"both: m_x"),("both",2,"both: m_y"),
      ("viscous alone",2,"visc: m_y"),("triangles",2,"tri: m_y")]
fig,axs=plt.subplots(2,2,figsize=(10,6.4),sharey=True)
for ax,(v,sa) in zip(axs.flat,[("0.8","60"),("0.8","15"),("0.0","60"),("0.0","15")]):
    for j,(ch,lab,mk) in enumerate([("ref","nearest6, lab, step","o"),("turn","sectors, cell, turn","s"),("step","sectors, cell, step","^")]):
        xs=[];ys=[];es=[]
        for i,(kind,c,_) in enumerate(cats):
            vals=[r[c] for r in d[(ch,v,sa,kind)]]
            xs.append(i+0.22*(j-1)); ys.append(st.mean(vals)); es.append(st.stdev(vals)/len(vals)**.5)
        ax.errorbar(xs,ys,yerr=es,fmt=mk,capsize=2,ms=5,label=lab)
    ax.axhline(1,color="0.5",lw=0.8)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[2] for c in cats],rotation=40,fontsize=9)
    ax.set_title(f"v = {v}, s_a ≈ {sa}",fontsize=10); ax.set_ylim(0.97,1.03)
axs[0,0].set_ylabel("spread / exact"); axs[1,0].set_ylabel("spread / exact")
axs[0,0].legend(fontsize=9,loc="lower left")
fig.tight_layout(); fig.savefig(sys.argv[2],dpi=200); print("wrote",sys.argv[2])
