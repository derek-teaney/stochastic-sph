# sstar_frozen_plot.py — the frozen decay of a smooth wave with the short star (S3 of
# docs/short_star.tex), from sstar_frozen.txt (columns: case t wave rough).
# Usage: python sstar_frozen_plot.py sstar_frozen.txt   writes sstar_frozen.png to SR_FIGDIR
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = [l.split() for l in open(sys.argv[1]).read().splitlines()[1:]]
cases = list(dict.fromkeys(r[0] for r in rows))
configs = list(dict.fromkeys(c.rsplit("_j", 1)[1] for c in cases))
schemes = list(dict.fromkeys(c.rsplit("_j", 1)[0] for c in cases))
title = {"0.0": "lattice", "0.3": "jitter 0.3a", "1.0": "jitter 1a",
         ":hmc": "positions from hybrid Monte Carlo", "hmc": "positions from hybrid Monte Carlo"}
lab = {"triangles": "triangles (nearest six)", "kernel_2a": r"short star, kernel $R_s=2a$",
       "flat_1.5a": r"short star, flat $R_s=1.5a$",
       "kernel_2a_filter": r"kernel $R_s=2a$ + filter $\tau_b=2\Delta t$"}

# exact rate: nu k^2 with nu = (eta/s)/T_rel = 0.5/2 (s = 4, sigma = 1), k = 2 pi/36
G = 0.25 * (2 * np.pi / 36) ** 2
fig, axs = plt.subplots(2, len(configs), figsize=(4.2 * len(configs), 7), sharex=True)
for j, cf in enumerate(configs):
    for i, sc in enumerate(schemes):
        d = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows
                      if r[0] == f"{sc}_j{cf}"])
        if len(d) == 0:
            continue
        axs[0, j].plot(d[:, 0], d[:, 1], color=f"C{i}", label=lab.get(sc, sc))
        axs[1, j].semilogy(d[:, 0], np.maximum(d[:, 2], 1e-12), color=f"C{i}",
                           label=lab.get(sc, sc))
    t = np.linspace(0, 16, 50)
    axs[0, j].plot(t, np.exp(-G * t), "k:", lw=1.2, label=r"exact $e^{-\nu k^2 t}$")
    axs[0, j].set_ylim(0.8, 1.005)
    axs[0, j].set_title(title.get(cf, cf), fontsize=10)
    axs[1, j].set_xlabel(r"$t$ [$a$, $c=1$]", fontsize=10)
    for a in axs[:, j]:
        a.tick_params(labelsize=9)
axs[0, 0].set_ylabel("projection on the wave / start", fontsize=10)
axs[1, 0].set_ylabel("rough momentum / wave amplitude", fontsize=10)
axs[0, -1].legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1))
fig.suptitle(r"Frozen positions, the deterministic viscous step alone: a longitudinal wave, "
             r"$kh=0.52$, $\eta/s=0.5$", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(os.environ.get("SR_FIGDIR", "."), "sstar_frozen.png"), dpi=200,
            bbox_inches="tight")
