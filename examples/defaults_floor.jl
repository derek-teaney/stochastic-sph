# defaults_floor.jl — stage 3 at rest: the measured shear viscosity against the input, in the units of
# the run without viscosity, h/√s_a.  Two panels:
#   (a) ν = Γ_shear/q² at the smallest q (k1 h = 0.52) against ν_0 = (η/s)/T_rel, both over h/√s_a; the
#       runs with SR_NOVISC=1 at ν_0 = 0; the line ν = ν_0.  Does the method reach a viscosity below some
#       floor, and is that floor ~ h/√s_a?
#   (b) the runs without viscosity: ν_int/(h/√s_a) against qh at s_a = 15, 60, 240 (h/a = 3) and h/a = 2.
#       Does ν_int scale as h/√s_a?
#
# Reads:  the rows of defaults_cross.jl DC_NUFILE (set, s_a, h/a, h, ν_0, novisc, j, qh, ν, dν); with
#         DF_HELFAND=<file>[,<file>...] the curves η_H(τ)/η_0 of helfand_analysis.jl (HELFAND_OUT), channel xy at
#         the τ nearest 1.8 (0.5 for the sets with the finer lag grid, whose plateau is earlier), drawn as
#         diamonds in (a) for the sets with a viscous step (the runs without one have no plateau).
# Writes: defaults_s3_floor.png in SR_FIGDIR; the table to stdout.
#
# Run (login node): julia --project=. examples/defaults_floor.jl <nu.txt>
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

rows = [split(l) for l in eachline(ARGS[1]) if !isempty(strip(l))]
R = [(set=r[1], sa=parse(Float64, r[2]), ha=parse(Float64, r[3]), h=parse(Float64, r[4]),
      ν0=parse(Float64, r[5]), nv=r[6] == "1", j=parse(Int, r[7]), qh=parse(Float64, r[8]),
      ν=parse(Float64, r[9]), dν=parse(Float64, r[10])) for r in rows]
u(r) = r.h / sqrt(r.sa) * sqrt(unitf(r.set))      # the unit h√⟨v_x²⟩ (h/√s_a without UNIT_F)

# η_H/η_0 (xy) of each set at its plateau lag
HF = Dict{String,Tuple{Float64,Float64}}()
for file in split(get(ENV, "DF_HELFAND", ""), ",")
    isempty(file) && continue
    hr = [split(l) for l in eachline(file) if !startswith(l, "#")]
    for set in unique(x[1] for x in hr)
        R = [x for x in hr if x[1] == set && x[2] == "xy"]
        τs = [parse(Float64, x[3]) for x in R]
        target = minimum(τs) < 0.01 ? 0.5 : 1.8
        i = argmin(abs.(τs .- target))
        HF[set] = (parse(Float64, R[i][4]), parse(Float64, R[i][5]))
    end
end

println("set                  s_a  h/a   nu0/u    nu/u(k1)   nu/nu0")
for r in sort(filter(r -> r.j == 1, R); by=r -> (r.ha, r.sa, r.ν0))
    @printf("%-18s %6.1f %4g  %6.3f   %6.3f(%2.0f)  %s\n", r.set, r.sa, r.ha, r.ν0 / u(r), r.ν / u(r),
            1e3 * r.dν / u(r), r.nv ? "--" : @sprintf("%.3f", r.ν / r.ν0))
end

# DF_OTHER=1: the figure of the other estimators (defaults_s3_other.png): panel (a) with the runs without
# viscous step at ν_0 = 0 (and DF_HELFAND, DF_BOX if given), panel (b) those runs against qh.  Without it the
# main figure (defaults_s3_floor.png): the shear mode at k_1 of the sets with the viscous step only.
const OTHER = get(ENV, "DF_OTHER", "0") == "1"
fig, axs = OTHER ? subplots(1, 2; figsize=(11, 5.0)) : subplots(1, 1; figsize=(6.2, 5.6))
ax = OTHER ? axs[1] : axs
sas = sort(unique(r.sa for r in R if r.ha == 3))
mk = Dict(15.0 => "v", 60.0 => "o", 240.0 => "^")
near(sa) = argmin(k -> abs(log(sa / k)), collect(keys(mk)))      # 15, 60 or 240
col = Dict(3.0 => "C0", 2.0 => "C3")
colr(r) = near(r.sa) == 15.0 ? "C1" : col[r.ha]      # s_a = 15: where 1/s_a misses ⟨v_x²⟩ most
for r in filter(r -> r.j == 1 && (OTHER || !r.nv), R)
    m = r.ha == 2 ? "s" : mk[near(r.sa)]
    filled = r.ha == 3 && near(r.sa) == 60 && r.set != "s3_centre_nv"
    ax.errorbar(r.ν0 / u(r), r.ν / u(r); yerr=r.dν / u(r), fmt=m, color=colr(r),
                mfc=filled ? colr(r) : "white", capsize=2)
end
for r in filter(r -> r.j == 1 && !r.nv && haskey(HF, r.set), R)
    m, e = HF[r.set]
    ax.errorbar(r.ν0 / u(r) + 0.012, m * r.ν0 / u(r); yerr=e * r.ν0 / u(r), fmt="D", ms=4, color="0.35",
                mfc="white", capsize=2)
end
# DF_V2: s_a⟨v_x²⟩ per set (set, value at t → 0 from the particle MSD); each point is joined by a thin
# line to where it lands with the measured variance in the unit, h√⟨v_x²⟩ in place of h/√s_a (both
# axes divided by √(s_a⟨v_x²⟩)); the sets at s_a = 15, where 1/s_a is the worst estimate, are labelled
if haskey(ENV, "DF_V2")
    F = Dict(split(l)[1] => parse(Float64, split(l)[2]) for l in eachline(ENV["DF_V2"]) if !isempty(strip(l)))
    for r in filter(r -> r.j == 1 && haskey(F, r.set), R)
        c = sqrt(F[r.set])
        x, y = r.ν0 / u(r), r.ν / u(r)
        ax.annotate(""; xy=(x / c, y / c), xytext=(x, y),
                    arrowprops=Dict("arrowstyle" => "->", "color" => "0.45", "lw" => 0.8, "shrinkA" => 4, "shrinkB" => 0))
    end
end
# DF_BOX: a ν file of the larger box (L/h = 24), drawn at its k_1h = 0.26 as stars
haskey(ENV, "DF_BOX") && for l in eachline(ENV["DF_BOX"])
    b = split(l)
    b[7] == "1" || continue
    ub = parse(Float64, b[4]) / sqrt(parse(Float64, b[2])) * sqrt(unitf(b[1]))
    ax.errorbar(parse(Float64, b[5]) / ub - 0.012, parse(Float64, b[9]) / ub; yerr=parse(Float64, b[10]) / ub,
                fmt="*", ms=9, color="C2", capsize=2)
end
x = range(0, 1.0; length=10)
ax.plot(x, x, "k:"; lw=1)
ax.set_xlabel("\$\\nu_0/\\nu_{\\rm mic}\$  (input), \$\\nu_{\\rm mic}=h\\sqrt{\\langle v_x^2\\rangle}\$")
ax.set_ylabel("\$\\nu/\\nu_{\\rm mic}\$  (measured, \$k_1h=0.52\$)")
ax.set_xlim(-0.05, 1.0); ax.set_ylim(0, 1.4)
ax.set_title("(a) measured against input viscosity")
hs = [ax.plot([], [], "o"; color="C0")[1], ax.plot([], [], "v"; color="C1", mfc="white")[1],
      ax.plot([], [], "^"; color="C0", mfc="white")[1], ax.plot([], [], "s"; color="C3", mfc="white")[1],
      ax.plot([], [], "k:")[1]]
labs = ["\$h/a=3,\\ s_a=60\$ (\$\\eta/s\$ scan)", "\$s_a=15\$ (\$s_a\\langle v_x^2\\rangle=1.29\$)", "\$s_a=240\$",
        "\$h/a=2\$", "\$\\nu=\\nu_0\$"]
if OTHER
    push!(hs, ax.plot([], [], "o"; color="C0", mfc="white")[1])
    push!(labs, "no viscous step (\$\\nu_0=0\$)")
end
if haskey(ENV, "DF_HELFAND")
    push!(hs, ax.plot([], [], "D"; color="0.35", mfc="white", ms=4)[1])
    push!(labs, "Helfand \$\\eta_H\$ (\$k\\to0\$)")
end
if haskey(ENV, "DF_BOX")
    push!(hs, ax.plot([], [], "*"; color="C2", ms=9)[1])
    push!(labs, "\$L/h=24\$, \$k_1h=0.26\$")
end
ax.legend(hs, labs; loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=OTHER ? 3 : 2, fontsize=9)
if !OTHER
    ax.set_ylim(0, 1.1)
    ax.set_title("measured against input viscosity (shear mode at \$k_1\$)")
    fig.tight_layout()
    fig.savefig(figpath("defaults_s3_floor.png"); dpi=200)
    println("wrote ", figpath("defaults_s3_floor.png"))
    exit()
end

ax = axs[2]
for (k, set) in enumerate(["s3_nv_s15", "s3_centre_nv", "s3_nv_s240", "s3_nv_ha2"])
    S = sort(filter(r -> r.set == set, R); by=r -> r.qh)
    isempty(S) && continue
    r1 = S[1]
    ax.errorbar([r.qh for r in S], [r.ν / u(r) for r in S]; yerr=[r.dν / u(r) for r in S],
                fmt=(r1.ha == 2 ? "s" : mk[near(r1.sa)]) * "-", color=colr(r1), capsize=2,
                label=@sprintf("\$h/a=%g,\\ s_a=%.0f\$", r1.ha, r1.sa))
end
ax.set_xlabel("\$qh\$")
ax.set_ylabel("\$\\nu_{\\rm int}/\\nu_{\\rm mic}\$")
ax.set_ylim(0, 1.4)
ax.set_title("(b) no viscous step: \$\\nu_{\\rm int}=\\Gamma_{\\rm shear}/q^2\$")
ax.legend(; loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(figpath("defaults_s3_other.png"); dpi=200)
println("wrote ", figpath("defaults_s3_other.png"))
