# delta_statics_plot.py — item 4 (four_particle_results.tex, sec:tri): the statics of the departure Δ_a from the
# files of examples/delta_statics.jl (one configuration per file), against n h², wc4 and wc6.
# Run: python3 examples/delta_statics_plot.py <root with dS_<kernel>_h<h/a>/> <out.png>
import sys, glob, os, re, math
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
root, out = sys.argv[1], sys.argv[2]
rows = []
for f in sorted(glob.glob(os.path.join(root, "dS_*", "*_delta.txt"))):
    head = open(f).readline()
    m = re.search(r"kernel (\w+), h/a = ([0-9.]+), n h² = ([0-9.]+)", head)
    r = {"k": m[1], "ha": float(m[2]), "nh2": float(m[3])}
    for l in open(f):
        if l.startswith("#"): continue
        t = l.split()
        r[t[0]] = [float(x) for x in t[2:]]          # mean, std, A^-1 sum, independent, ratio, C(r)
    rows.append(r); print(f"{r['k']} h/a={r['ha']:.0f} nh2={r['nh2']:.1f} std shear {r['shear'][1]:.4f} normal {r['normal'][1]:.4f} trace {r['trace'][1]:.4f} mean trace {r['trace'][0]:+.4f} indep shear {r['shear'][3]:.2e}")
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8))
for k, mk in (("wc4", "o"), ("wc6", "s")):
    rs = [r for r in rows if r["k"] == k]
    x = [r["nh2"] for r in rs]
    axs[0].loglog(x, [r["shear"][1] for r in rs], mk, color="C0", label=f"shear, {k}")
    axs[0].loglog(x, [r["normal"][1] for r in rs], mk, color="C1", mfc="none", label=f"normal, {k}")
    axs[0].loglog(x, [r["trace"][1] for r in rs], mk, color="C2", label=f"trace, {k}")
    axs[1].loglog(x, [-r["trace"][0] for r in rs], mk, color="C2", label=k)
    axs[2].loglog(x, [r["shear"][3] for r in rs], mk, color="C0", label=k)
xx = [10, 30]
axs[0].loglog(xx, [0.127 / math.sqrt(v) for v in xx], "k:", lw=1, label=r"$0.127/\sqrt{nh^2}$")
axs[0].set_ylabel(r"std of $\Delta_a$ over the particles"); axs[0].legend(fontsize=8)
axs[1].set_ylabel(r"$-\langle\Delta^{ii}_a/2\rangle$"); axs[1].legend(fontsize=9)
axs[2].set_ylabel(r"$\sum_a V_a^2\delta\Delta_{xy}^2/(Ah^2)$"); axs[2].legend(fontsize=9)
for ax, t in zip(axs, ("(a) the spread", "(b) the mean of the trace", "(c) uncorrelated k = 0 sum, shear")):
    ax.set_xlabel(r"$nh^2$"); ax.set_title(t, fontsize=10)
fig.tight_layout(); fig.savefig(out, dpi=200); print("wrote", out)
