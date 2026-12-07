#!/usr/bin/env python3
"""convert_campaign.py — convert an old campaign file to the inputs of 2026-12-06.

    python3 nersc/convert_campaign.py nersc/campaign_<name>.txt

writes nersc/campaign_<name>_v2.txt beside it (docs/inputs_plan.tex, "Rerunning the old
campaigns", and its amendments).  The old file is not changed: it is the record of what was
run at its commit.

The file is dated by the commit that added it (git), and each line is converted with the
settings and the defaults of that date:

  after the units change (6022470, 2026-11-28):
    SR_ETAHAT  -> SR_ETABYS  = c_s * SR_ETAHAT (exactly what the code computed; c_s from the
                  line's SR_CS2, else the conformal 1/sqrt(d)); absent in a driver whose
                  default was 0.35 (equilibrium.jl, stability.jl): c_s * 0.35, written out
    SR_ZETAHAT -> SR_ZETABYS = c_s * SR_ZETAHAT
    SR_SREL0   -> SR_SREL0HD = SR_SREL0 * h^d (the line's SR_H, else 0.05); absent in a
                  driver that reads the temperature: 1e6 * h^d, written out
    SR_EOS_SLAMBDA -> SR_EOS_LAMBDAH = h (SR_EOS_SLAMBDA/sigma)^(1/d)
  before it (and after the prune of 2026-11-27), the EOS had no sigma: s = (1 + c_s^2) T^(1/c_s^2)
    SR_EOS_SIGMA = 1 + c_s^2 (3/2 at d = 2, 4/3 at d = 3), written out
    SR_ETAS    -> SR_ETABYS  = SR_ETAS (default 0.2, written out)
    SR_ZETAS   -> SR_ZETABYS = SR_ZETAS
    SR_SREL0 (SR_S0) -> SR_SREL0HD as above
    SR_CS2 off conformal: SR_EOS_LAMBDAH = h (Lambda = 1); such lines are also listed for a
    check by hand (the reference volume of split changed with the units)
  before stage 1 of the defaults (c88a358, 2026-12-07): SPH_KERNEL=wc2 and (stochastic drivers)
    SPH_RENORM=split written out where the line did not set them; stability.jl without arguments
    gets h/a = 2.
  before the prune of 2026-11-27: not converted (their defaults, the Hamiltonian, the ideal
    step, the start, the renormalization, are not those of the present code); listed.

A line that sets a removed option (the prune of 2026-11-27, SR_JITTER, SR_KERNEL_METRIC, a
removed value) or runs a driver that no longer exists is listed, not converted.

The values s_rel,0 h^d are decimal products (2.956e4 * 0.05^2 = 73.9); they need not return
s_rel,0 to the last bit in the code (73.9 * 400 = 29560.000000000004), so a rerun agrees with
the stored run statistically, not bit for bit (accepted, owner 2026-12-06).
"""
import os
import re
import subprocess
import sys
from decimal import Decimal
from math import sqrt

UNITS = "6022470"        # Units step 2: SR_ETAHAT (step 1, bae919f, a minute before: sigma)
PRUNE_END = "cfd6988"    # the last retirement of the prune of 2026-11-27 (SR_POSITIONS, SR_BATH)
DEFAULTS1 = "c88a358"    # stage 1 of docs/defaults_plan.tex: sscheme, wc4, h/a = 3 (stability.jl) the defaults
DETERMINISTIC_DRIVERS = {"sound.jl", "gaussian.jl"}

TEMPERATURE_DRIVERS = {"equilibrium.jl", "stability.jl", "hmc_positions.jl"}
ETAHAT_035_DRIVERS = {"equilibrium.jl", "stability.jl"}       # default eta-hat 0.35
ETAS_DRIVERS = {"equilibrium.jl", "stability.jl", "sound.jl", "gaussian.jl"}
SIGMA_DRIVERS = {"equilibrium.jl", "stability.jl", "hmc_positions.jl", "eos_measure.jl",
                 "gaussian.jl"}
REMOVED = {"SR_LAMBDA", "SPH_MEASURE", "SPH_DISSIPATION", "SPH_IDEAL", "SR_GRID",
           "SPH_HAMILTONIAN", "SPH_VOLUME", "SR_POSITIONS", "SR_BATH", "SR_JITTER",
           "SR_KERNEL_METRIC"}
REMOVED_VALUES = {("SPH_RENORM", "legendre"), ("SPH_RENORM", "1"), ("SPH_SSCHEME_FORM", "full"),
                  ("SR_START", "eq"), ("SR_START", "thermal")}


def git(*args):
    return subprocess.run(["git", *args], stdout=subprocess.PIPE, universal_newlines=True).stdout.strip()


def is_after(ancestor, commit):
    return subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, commit]).returncode == 0


def fmt(x):
    """A float as the shortest string that parses back to it."""
    return repr(float(x))


def convert_line(line, regime, old_defaults=True):
    """Returns (new line, None) or (None, the reason it is not converted)."""
    left, sep, right = line.partition(" -- ")
    if not sep:
        return None, "no ' -- ' between the settings and the command"
    tokens = left.split()
    tag, count, envs = tokens[0], tokens[1], tokens[2:]
    env = {}
    order = []
    for t in envs:
        k, _, v = t.partition("=")
        env[k] = v
        order.append(k)
    m = re.search(r"examples/([A-Za-z0-9_]+\.jl)", right)
    driver = m.group(1) if m else ""
    if driver and not os.path.exists(os.path.join("examples", driver)):
        return None, f"the driver {driver} no longer exists"

    for k, v in env.items():
        if k in REMOVED:
            return None, f"{k} was removed"
        if (k, v) in REMOVED_VALUES:
            return None, f"{k}={v} was removed"

    if "SPH_SSCHEME_BETA" in env:                 # a pure rename (2026-11-26)
        env["SPH_SSCHEME_BRHO"] = env.pop("SPH_SSCHEME_BETA")
        order[order.index("SPH_SSCHEME_BETA")] = "SPH_SSCHEME_BRHO"
    if "SR_S0" in env:                            # renamed SR_SREL0 on 2026-11-23
        env["SR_SREL0"] = env.pop("SR_S0")
        order[order.index("SR_S0")] = "SR_SREL0"

    d = int(env.get("SR_PHYS_DIM", "2"))
    cs2_set = "SR_CS2" in env and float(env["SR_CS2"]) > 0
    cs2 = float(env["SR_CS2"]) if cs2_set else 1.0 / d
    cs = sqrt(cs2)
    h = Decimal(env.get("SR_H", "0.05"))
    if driver == "stability.jl":
        h = Decimal("0.05")                       # fixed in the driver
    note = None

    new = {}
    drop = set()
    if regime == "units":
        if "SR_ETAHAT" in env:
            new["SR_ETABYS"] = fmt(cs * float(env["SR_ETAHAT"]))
            drop.add("SR_ETAHAT")
        elif driver in ETAHAT_035_DRIVERS:
            new["SR_ETABYS"] = fmt(cs * 0.35)
        if "SR_ZETAHAT" in env:
            new["SR_ZETABYS"] = fmt(cs * float(env["SR_ZETAHAT"]))
            drop.add("SR_ZETAHAT")
        if "SR_EOS_SLAMBDA" in env:
            sl = float(env["SR_EOS_SLAMBDA"])
            drop.add("SR_EOS_SLAMBDA")
            if sl > 0:
                sigma = float(env.get("SR_EOS_SIGMA", "1"))
                new["SR_EOS_LAMBDAH"] = fmt(float(h) * (sl / sigma) ** (1 / d))
    else:                                          # before the units change
        if driver in ETAS_DRIVERS:
            new["SR_ETABYS"] = env.get("SR_ETAS", "0.2")
        drop.add("SR_ETAS")
        if "SR_ZETAS" in env:
            new["SR_ZETABYS"] = env["SR_ZETAS"]
            drop.add("SR_ZETAS")
        if driver in SIGMA_DRIVERS:
            new["SR_EOS_SIGMA"] = fmt(1 + cs2)
        if cs2_set and cs2 != 1.0 / d:
            new["SR_EOS_LAMBDAH"] = str(h)         # Lambda = 1
        if cs2_set:
            note = "c_s^2 set before the units change: check the reference volume of split by hand"

    if driver in TEMPERATURE_DRIVERS:
        srel0 = Decimal(env.get("SR_SREL0", "1e6"))
        new["SR_SREL0HD"] = str((srel0 * h ** d).normalize())
    drop.add("SR_SREL0")

    # before stage 1 of the defaults (2026-12-07): split, Wendland C2 and h/a = 2 in stability.jl
    # were the defaults; written out where the line relied on them
    if old_defaults:
        if "SPH_KERNEL" not in env:
            new["SPH_KERNEL"] = "wc2"
        if "SPH_RENORM" not in env and driver not in DETERMINISTIC_DRIVERS:
            new["SPH_RENORM"] = "split"
        if driver == "stability.jl" and re.search(r"examples/stability\.jl\s*$", right):
            right = right.rstrip() + " 2"

    out = []
    for k in order:
        if k in drop:
            continue
        out.append(f"{k}={new.pop(k) if k in new else env[k]}")
    out += [f"{k}={v}" for k, v in new.items()]
    return f"{tag:<20} {count:>3}  {' '.join(out)}  -- {right}", note


def main(path):
    add = git("log", "--diff-filter=A", "--format=%h", "-1", "--", path)
    if not add:
        sys.exit(f"{path}: not in git")
    date = git("log", "-1", "--format=%ad", "--date=short", add)
    if not is_after(PRUNE_END, add):
        regime = "prune"
    elif is_after(UNITS, add):
        regime = "units"
    else:
        regime = "pre-units"

    old_defaults = not is_after(DEFAULTS1, add)
    lines = open(path).read().splitlines()
    body, listed, notes = [], [], []
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if regime == "prune":
            listed.append((line, "the file is from before the prune of 2026-11-27"))
            continue
        new, why = convert_line(line, regime, old_defaults)
        if new is None:
            listed.append((line, why))
        else:
            body.append(new)
            if why:
                notes.append((line.split()[0], why))

    name = os.path.basename(path)
    out = path[:-4] + "_v2.txt"
    head = [f"# Converted from {name} (added in {add}, {date}) by nersc/convert_campaign.py",
            "# for the inputs of 2026-12-06 (docs/inputs_plan.tex): SR_ETABYS, SR_ZETABYS, SR_SREL0HD,",
            {"units": "# SR_EOS_LAMBDAH; the file is after the units change of 2026-11-28 (eta/s = c_s eta-hat).",
             "pre-units": "# SR_EOS_SIGMA; the file is before the units change of 2026-11-28 (sigma = 1 + c_s^2).",
             "prune": "# nothing converted: the file is from before the prune of 2026-11-27."}[regime],
            "# Written out, the defaults of the file's date: SPH_KERNEL=wc2, SPH_RENORM=split (before 2026-12-07)." if old_defaults else
            "# The defaults of 2026-12-07 (sscheme, wc4) apply.",
            "# A rerun agrees with the stored runs statistically, not bit for bit (s_rel,0 h^d need not",
            "# round-trip to the last bit)."]
    for tag, why in notes:
        head.append(f"# check: {tag}: {why}")
    for line, why in listed:
        head.append(f"# not converted ({why}): {line.strip()}")
    with open(out, "w") as f:
        f.write("\n".join(head + body) + "\n")
    print(f"{out}: {len(body)} lines converted, {len(listed)} listed, {len(notes)} to check ({regime})")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        main(p)
