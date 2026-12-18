# coverage_frozen.py — the frozen-set decay of a smooth wave (docs/set_coverage.tex).
# Usage: python coverage_frozen.py frozen.txt   (columns: case t wave rough); writes coverage_frozen.png
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows = [l.split() for l in open(sys.argv[1]).read().splitlines()[1:]]
cases = sorted(set(r[0] for r in rows), key=lambda c: (c.split("_j")[1], c))
lab = {"nearest6_j0.0": "nearest six, lattice", "sectors_j0.0": "sectors, lattice",
       "nearest6_j0.3": "nearest six, jitter 0.3a", "sectors_j0.3": "sectors, jitter 0.3a"}
sty = {"nearest6_j0.0": ("C0", "-"), "sectors_j0.0": ("C3", "-"), "nearest6_j0.3": ("C0", "--"), "sectors_j0.3": ("C3", "--")}
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for c in cases:
    t = np.array([float(r[1]) for r in rows if r[0] == c]); w = np.array([float(r[2]) for r in rows if r[0] == c])
    g = np.array([float(r[3]) for r in rows if r[0] == c])
    col, ls = sty[c]
    ax[0].plot(t, w, color=col, ls=ls, label=lab[c]); ax[1].plot(t, g, color=col, ls=ls, label=lab[c])
t0 = np.array([float(r[1]) for r in rows if r[0] == "nearest6_j0.0"]); w0 = np.array([float(r[2]) for r in rows if r[0] == "nearest6_j0.0"])
G = -np.log(w0[1]) / t0[1]
ax[0].plot(t0, np.exp(-G * t0), color="k", ls=":", lw=1, label=r"$e^{-\Gamma t}$, first step")
ax[0].set_xlabel(r"$t$"); ax[0].set_ylabel("projection on the wave / start"); ax[0].set_title("the smooth wave")
ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel("rough part / wave amplitude"); ax[1].set_title("momentum left after the wave is subtracted")
ax[1].legend(fontsize=9)
ax[0].legend(fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(os.environ.get("SR_FIGDIR", "."), "coverage_frozen.png"), dpi=200)
