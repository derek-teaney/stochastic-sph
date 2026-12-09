# defaults_v08_lambda.jl — the shift of the shear viscosity at v = 0.8 against λ (as fig:s3lambda), with
# k along and transverse to the flow apart, and ν against the fluid-frame wave number.
#
# Input: the ν files of defaults_cross.jl, at rest (10 columns) and at v (DC_V=v, 14 columns: ν along and
# transverse in 11–14).  A set v08_<x> is compared with its rest set s3_<x>.
#
# The fluid-frame wave number: k along the flow is k/γ in the fluid frame, k transverse is k.  The unit
# h/√s_a uses the rest s_a.  λ = 1/[(ν0/u)² nh²], nh² = (2/√3)(h/a)².
#
# Run (login node): julia --project=. examples/defaults_v08_lambda.jl <nu_rest.txt> <nu_v08.txt>
# Writes defaults_v08_lambda.png in SR_FIGDIR.
using Printf
include(joinpath(@__DIR__, "plotsetup.jl"))

# the unit of viscosity h√⟨v_x²⟩ (docs: sec:s3hfunit): UNIT_F = comma-separated files "set f", f = s_a⟨v_x²⟩
# (rest; at v the fluid-frame value γ s_a⟨v'^2⟩, which includes the fluid-frame kernel scale √γ h), so that
# the unit is (h/√s_a)·√f with the rest s_a.  Without UNIT_F (or for a set not listed) f = 1: h/√s_a.
const UNITF = Dict{String,Float64}()
for file in split(get(ENV, "UNIT_F", ""), ",")
    isempty(file) && continue
    for l in eachline(file)
        w = split(l)
        isempty(w) || (UNITF[w[1]] = parse(Float64, w[2]))
    end
end
unitf(set) = get(UNITF, set, 1.0)

const V = parse(Float64, get(ENV, "DV_V", "0.8"))
const GAMMA = 1 / sqrt(1 - V^2)

function readnu(file)
    out = Dict{String,Vector{Vector{Float64}}}()
    for l in eachline(file)
        r = split(l)
        isempty(r) && continue
        push!(get!(out, r[1], Vector{Float64}[]), parse.(Float64, r[2:end]))
    end
    return out
end

restname(n) = replace(replace(replace(n, "v08_" => "s3_"), "lam16_9" => "lam16"), "lam1_9" => "lam1")

R = readnu(ARGS[1])
M = readnu(ARGS[2])
names = sort([n for n in keys(M) if haskey(R, restname(n))])

# columns (from 1): sa ha h ν0 nv j qh ν dν [νx dνx νy dνy]
lam(r) = r[5] == 1 ? NaN : 1 / ((r[4] / (r[3] / sqrt(r[1])))^2 * (2 / sqrt(3)) * r[2]^2)

cols = Dict("v08_centre" => "k", "v08_lam16_9" => "C3", "v08_lam1_9" => "C0", "v08_lh03" => "C2", "v08_lh12" => "C1",
            "v08_centre_ha2" => "C4", "v08_centre_nv" => "0.55")

fig = figure(; figsize=(11, 9))
ax = fig.add_subplot(2, 1, 1)
for n in filter(n -> R[restname(n)][1][5] == 0, names)
    r = R[restname(n)][1]
    m = M[n][1]
    l = lam(r)
    c = get(cols, n, "C9")
    scan = startswith(n, "v08_s60")
    ν0 = r[4]
    lab(s) = (scan && n != first(filter(x -> startswith(x, "v08_s60"), names))) ? nothing : s
    nm = scan ? "\$\\eta/s\$ scan" : replace(n, "v08_" => "")
    ax.errorbar([l / 1.08], [r[8] / ν0 - 1], [r[9] / ν0]; fmt="o", color=c, ms=6, capsize=2,
                label=lab(nm * ": rest"))
    ax.errorbar([l], [m[10] / ν0 - 1], [m[11] / ν0]; fmt=">", color=c, mfc="white", ms=7, capsize=2,
                label=lab(nm * ": \$v=0.8\$, \$k\$ along"))
    ax.errorbar([l * 1.08], [m[12] / ν0 - 1], [m[13] / ν0]; fmt="^", color=c, mfc="white", ms=7, capsize=2,
                label=lab(nm * ": \$v=0.8\$, \$k\$ transverse"))
end
ax.axhline(0; color="gray", lw=0.6)
ax.set_xscale("log")
lams = [1, 4, 8, 16, 64, 256] ./ 9
ax.set_xticks(lams)
ax.set_xticklabels([string(round(Int, 9l), "/9") for l in lams])
ax.minorticks_off()
ax.set_yscale("symlog"; linthresh=0.3)
ax.set_xlabel("\$\\lambda=1/[\\sigma(\\eta/s)^2]\$")
ax.set_ylabel("\$\\delta\\eta/\\eta_0\$ at \$k_1h=0.52\$")
ax.set_title("(a) the shift against \$\\lambda\$: at rest (filled), at \$v=0.8\$ with \$k\$ along (\$\\triangleright\$) and transverse (\$\\triangle\$)")
ax.legend(; fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=1)

# (b)–(e): ν/u against the fluid-frame k'h for four sets
for (i, n) in enumerate(("v08_s60_eta0.25", "v08_s60_eta0.125", "v08_centre", "v08_centre_ha2"))
    local ax = fig.add_subplot(2, 4, 4 + i)
    rr = R[restname(n)]
    mm = M[n]
    ur = rr[1][3] / sqrt(rr[1][1]) * sqrt(unitf(restname(n)))     # the unit at rest and in motion
    um = rr[1][3] / sqrt(rr[1][1]) * sqrt(unitf(n))
    ax.errorbar([r[7] for r in rr], [r[8] / ur for r in rr], [r[9] / ur for r in rr]; fmt="o-", color="k", ms=5,
                capsize=2, label="rest")
    ax.errorbar([m[7] / GAMMA for m in mm], [m[10] / um for m in mm], [m[11] / um for m in mm]; fmt=">-", color="C0",
                mfc="white", ms=6, capsize=2, label="\$k\$ along")
    ax.errorbar([m[7] for m in mm], [m[12] / um for m in mm], [m[13] / um for m in mm]; fmt="^-", color="C3",
                mfc="white", ms=6, capsize=2, label="\$k\$ transverse")
    rr[1][5] == 0 && ax.axhline(rr[1][4] / ur; color="gray", ls=":", lw=0.8)
    ax.set_ylim(0, 1.6)
    ax.set_xlim(0.2, 1.7)
    ax.set_title("(" * "bcde"[i] * ") " * replace(n, "v08_" => ""); fontsize=10)
    ax.set_xlabel("fluid-frame \$k'h\$")
    i == 1 && ax.set_ylabel("\$\\nu/\\nu_{\\rm mic}\$")
    i == 1 && ax.legend(; fontsize=8, loc="upper right")
end
fig.tight_layout()
fig.savefig(figpath("defaults_v08_lambda.png"); dpi=200)
println("wrote ", figpath("defaults_v08_lambda.png"))
