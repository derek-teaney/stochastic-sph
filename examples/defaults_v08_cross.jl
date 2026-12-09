# defaults_v08_cross.jl — the shear viscosity of the fluid moving at v = 0.8 against the same labels at rest.
#
# Input: the ν files of defaults_cross.jl (DC_NUFILE), at rest and at v (DC_V=v, with the ν along and
# transverse to the flow in columns 11–14).  A set v08_<x> is compared with its rest set s3_<x>.
#
# The unit h/√s_a: s_a in the record of the moving fluid is γ times the rest value (the lab entropy per
# particle); the figure uses the rest value s_a/γ for both, so that the axes are those of fig:s3floor.
#
# Run (login node): julia --project=. examples/defaults_v08_cross.jl <nu_rest.txt> <nu_v08.txt>
# Env: DV_V (default 0.8); DV_HELFAND_REST, DV_HELFAND_V (helfand.txt files, xy at τ nearest 1.8).
# Writes defaults_v08_s3.png in SR_FIGDIR.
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
    rows = [split(l) for l in eachline(file) if !isempty(strip(l))]
    out = Dict{String,Vector{Any}}()
    for r in rows
        x = parse.(Float64, r[2:end])
        push!(get!(out, r[1], Any[]), x)
    end
    return out
end

# xy at the τ nearest 1.8
function readhelfand(file)
    H = Dict{String,Tuple{Float64,Float64}}()
    isempty(file) && return H
    hr = [split(l) for l in eachline(file) if !startswith(l, "#")]
    for set in unique(x[1] for x in hr)
        xs = [x for x in hr if x[1] == set && x[2] == "xy"]
        τs = [parse(Float64, x[3]) for x in xs]
        x = xs[argmin(abs.(τs .- 1.8))]
        H[set] = (parse(Float64, x[4]), parse(Float64, x[5]))
    end
    return H
end

restname(n) = replace(replace(replace(n, "v08_" => "s3_"), "lam16_9" => "lam16"), "lam1_9" => "lam1")

R = readnu(ARGS[1])
M = readnu(ARGS[2])
HR = readhelfand(get(ENV, "DV_HELFAND_REST", ""))
HM = readhelfand(get(ENV, "DV_HELFAND_V", ""))

# the first k of each set: columns sa ha h ν0 nv j qh ν dν [νx dνx νy dνy]
pairs = []
for n in sort(collect(keys(M)))
    rn = restname(n)
    haskey(R, rn) || continue
    r = R[rn][1]
    m = M[n][1]
    push!(pairs, (; name=n, rest=rn, sa=r[1], ha=r[2], h=r[3], ν0=r[4], nv=r[5] == 1, r, m))
end

println("δη/η_0 = ν/ν_0 − 1 at k_1 (modes) and η_H/η_0 − 1 (Helfand xy); ν/ν_mic, ν_mic = h√⟨v_x²⟩ (UNIT_F) at rest and in motion")
@printf("%-18s %4s %6s %7s | %10s %10s | %10s %10s | %8s %8s %8s %8s\n", "set", "h/a", "s_a", "ν0/u", "rest", "v=0.8",
        "H rest", "H v=0.8", "rest", "v", "along", "transv")
for p in pairs
    ur = p.h / sqrt(p.sa) * sqrt(unitf(p.rest))
    um = p.h / sqrt(p.sa) * sqrt(unitf(p.name))
    dr = p.nv ? NaN : p.r[8] / p.ν0 - 1
    ddr = p.nv ? NaN : p.r[9] / p.ν0
    dm = p.nv ? NaN : p.m[8] / p.ν0 - 1
    ddm = p.nv ? NaN : p.m[9] / p.ν0
    hr = get(HR, p.rest, (NaN, NaN))
    hm = get(HM, p.name, (NaN, NaN))
    @printf("%-18s %4g %6.1f %7.3f | %5.2f(%3.0f) %5.2f(%3.0f) | %5.2f(%3.0f) %5.2f(%3.0f) | %8.3f %8.3f %8.3f %8.3f\n",
            p.name, p.ha, p.sa, p.ν0 / ur, dr, 100ddr, dm, 100ddm, hr[1] - 1, 100hr[2], hm[1] - 1, 100hm[2],
            p.r[8] / ur, p.m[8] / um, p.m[10] / um, p.m[12] / um)
end

fig, axs = subplots(1, 2; figsize=(11, 4.8))

# (a) the shift at v against the shift at rest
ax = axs[1]
for p in filter(p -> !p.nv, pairs)
    dr = p.r[8] / p.ν0 - 1
    ddr = p.r[9] / p.ν0
    for (col, k, mk, lab) in ((10, 11, "o", "modes, \$k\$ along the flow"), (12, 13, "s", "modes, \$k\$ transverse"))
        ax.errorbar([dr], [p.m[col] / p.ν0 - 1], [p.m[k] / p.ν0]; xerr=[ddr], fmt=mk, ms=5, capsize=2,
                    color=mk == "o" ? "C0" : "C3", mfc="white", label=p === pairs[1] ? lab : nothing)
    end
    if haskey(HR, p.rest) && haskey(HM, p.name)
        ax.errorbar([HR[p.rest][1] - 1], [GAMMA^2 * HM[p.name][1] - 1], [GAMMA^2 * HM[p.name][2]];
                    xerr=[HR[p.rest][2]], fmt="D", ms=5, capsize=2, color="0.3", mfc="white",
                    label=p === pairs[1] ? "Helfand \$\\gamma^2\\eta_H\$" : nothing)
    end
end
lims = [-0.4, 12]
ax.plot(lims, lims; color="k", ls=":", lw=0.8, label="same as at rest")
ax.set_xscale("symlog"; linthresh=0.3)
ax.set_yscale("symlog"; linthresh=0.3)
ax.set_xlim(lims...)
ax.set_ylim(lims...)
ax.set_xlabel("\$\\delta\\eta/\\eta_0\$ at rest")
ax.set_ylabel("\$\\delta\\eta/\\eta_0\$ at \$v=0.8\$")
ax.set_title("(a) the shift, moving against at rest")
ax.legend(; fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

# (b) the floor plot of fig:s3floor with the moving sets, in the rest unit h/√s_a
ax = axs[2]
vis = filter(p -> !p.nv, pairs)      # the sets with the viscous step
for p in vis
    ur = p.h / sqrt(p.sa) * sqrt(unitf(p.rest))     # the unit at rest and in motion
    um = p.h / sqrt(p.sa) * sqrt(unitf(p.name))
    ax.errorbar([p.ν0 / ur], [p.r[8] / ur], [p.r[9] / ur]; fmt="o", ms=5, capsize=2, color="k",
                label=p === vis[1] ? "at rest" : nothing)
    x = p.ν0 / um
    ax.errorbar([x + 0.012], [p.m[10] / um], [p.m[11] / um]; fmt="o", ms=5, capsize=2, color="C0", mfc="white",
                label=p === vis[1] ? "\$v=0.8\$, \$k\$ along the flow" : nothing)
    ax.errorbar([x + 0.024], [p.m[12] / um], [p.m[13] / um]; fmt="s", ms=5, capsize=2, color="C3", mfc="white",
                label=p === vis[1] ? "\$v=0.8\$, \$k\$ transverse" : nothing)
end
ax.plot([0, 1.3], [0, 1.3]; color="k", ls=":", lw=0.8, label="\$\\nu=\\nu_0\$")
ax.set_xlim(-0.05, 1.3)
ax.set_ylim(0, 1.5)
ax.set_xlabel("\$\\nu_0/\\nu_{\\rm mic}\$")
ax.set_ylabel("\$\\nu/\\nu_{\\rm mic}\$ at \$k_1h=0.52\$")
ax.set_title("(b) measured against input viscosity")
ax.legend(; fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
fig.tight_layout()
fig.savefig(figpath("defaults_v08_s3.png"); dpi=200)
println("wrote ", figpath("defaults_v08_s3.png"))
