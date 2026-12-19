# sstar_figs.py — figures of docs/short_star_results.tex from the stored outputs:
#   sstar_rate.png: the one-step rate over the exact one, every realization, against R_s
#     (sstar_rate_poisson.txt, sstar_rate_hmc.txt from examples/sstar_rate.jl);
#   sstar_shear_late.png: |c(t)| of the shear wave l/h = 0.03, kh = 0.33 (the <tag>_mode.csv of
#     the S3 runs and of the triangles) on a log axis, with the exact e^{-Gamma t}.
# Usage: python sstar_figs.py RATEDIR S3DIR TRIDIR   writes to SR_FIGDIR
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rdir, s3, tri = sys.argv[1:4]
out = os.environ.get("SR_FIGDIR", ".")

# the one-step rate
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, pos, title in zip(axs, ("poisson", "hmc"),
                          ("Poisson positions", "positions from HMC")):
    rows = [l.split() for l in open(os.path.join(rdir, f"sstar_rate_{pos}.txt"))][1:]
    for j, (w, col, dx) in enumerate((("kernel", "C0", -0.04), ("flat", "C1", 0.04))):
        for R in ("1.5", "2.0", "2.5", "3.0"):
            y = [float(r[2]) for r in rows if r[0] == f"{w}_{R}a"]
            x = float(R) + dx + 0.01 * np.random.default_rng(1).standard_normal(len(y))
            ax.plot(x, y, "o", ms=3, color=col, alpha=0.6,
                    label=(f"short star, {w}" if R == "1.5" else None))
            ax.plot(float(R) + dx, np.median(y), "_", ms=14, mew=2, color=col)
    y = [float(r[2]) for r in rows if r[0] == "triangles"]
    ax.plot(1.0 + 0.01 * np.random.default_rng(2).standard_normal(len(y)), y, "s", ms=3,
            color="C2", alpha=0.6, label="triangles")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_ylim(0.85, 1.1)
    ax.set_xticks([1.0, 1.5, 2.0, 2.5, 3.0], ["triangles", "1.5", "2", "2.5", "3"])
    ax.set_xlabel(r"$R_s/a$", fontsize=10)
    ax.set_title(title + ", 20 realizations (bar: median)", fontsize=10)
    ax.tick_params(labelsize=9)
axs[0].set_ylabel(r"one-step rate / exact $\nu k^2$", fontsize=10)
axs[1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.suptitle(r"The rate of one deterministic viscous step on a longitudinal wave, $kh=0.52$, "
             r"$\eta/s=0.5$ (the momenta put back after each step)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(out, "sstar_rate.png"), dpi=200, bbox_inches="tight")

# the late shear: |c(t)| of one wave
def mode(d):
    b = os.path.basename(d.rstrip("/"))
    a = np.loadtxt(os.path.join(d, b + "_mode.csv"), delimiter=",", skiprows=1)
    return a[:, 0], np.hypot(a[:, 7], a[:, 8])

tag = "c4h3_shear_lh0.03_kl0.01"
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for lab, d, col in (("triangles", os.path.join(tri, "tri_q_" + tag), "C2"),
                    ("short star, kernel 2a", os.path.join(s3, "sk_" + tag), "C0"),
                    ("short star, flat 1.5a", os.path.join(s3, "sf_" + tag), "C1")):
    t, c = mode(d)
    ax.semilogy(t, c / c[0], color=col, label=lab)
import tomllib
with open(os.path.join(s3, "sk_" + tag, "sk_" + tag + ".toml"), "rb") as f:
    o = tomllib.load(f)["outcome"]
G = o.get("Gamma_exact", o.get("Gamma_hydro"))
ax.semilogy(t, np.exp(-G * t), "k:", label=r"exact $e^{-\Gamma t}$")
ax.set_xlabel(r"$t$ [$h$, $c=1$]", fontsize=10)
ax.set_ylabel(r"$|c(t)|/|c(0)|$ of the shear wave", fontsize=10)
ax.set_title(r"Shear wave, $\ell/h=0.03$, $kh=0.33$ (deterministic, the particles move)",
             fontsize=10)
ax.legend(fontsize=9)
ax.tick_params(labelsize=9)
fig.tight_layout()
fig.savefig(os.path.join(out, "sstar_shear_late.png"), dpi=200)

# the mean of the redraw against K (sstar_redraw_mean.txt from examples/sstar_redraw_mean.jl)
f = os.path.join(rdir, "sstar_redraw_mean_poisson.txt")
if os.path.exists(f):
    rows = [l.split() for l in open(f)][1:]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    Ks = ["K1", "K3", "K13", "K50", "full"]
    for w, col, dx in (("kernel_2.0a", "C0", -0.08), ("flat_1.5a", "C1", 0.08)):
        for i, K in enumerate(Ks):
            y = [float(r[3]) for r in rows if r[0] == f"{w}_{K}"]
            ax.plot(np.full(len(y), i + dx), y, "o", ms=3, color=col, alpha=0.6,
                    label=(w.replace("_", ", R_s = ") if i == 0 else None))
    ax.set_xticks(range(len(Ks)), ["1", "3", "13", "50", "full star"])
    ax.set_xlabel("four-member redraws per anchor and step, $K$", fontsize=10)
    ax.set_ylabel("damping of the wave by the redraw's mean\n/ viscous damping, per step",
                  fontsize=10)
    ax.set_title(r"Mean of the redraw (every redraw accepted), Poisson positions, $kh=0.52$, "
                 r"$\ell/h=0.083$", fontsize=9)
    ax.legend(fontsize=9)
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "sstar_redraw_mean.png"), dpi=200)
