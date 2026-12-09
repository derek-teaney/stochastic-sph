# defaults_helfand_modes.jl — the shear viscosity from the Helfand moment (k → 0) against the shear mode at
# the smallest wave number k_1, as functions of λ, at rest and at v = 0.8.  The sets without the viscous step
# are left out.
#
# Input: pairs "nu_file,helfand_file" (the ν files of defaults_cross.jl with DC_NUFILE; the η_H(τ) files of
# helfand_analysis.jl), rest first, then the moving ones after the word "--v".  At v the Helfand value is
# γ²η_H (the channel with k̂ ∥ v, kernel_dynamics.tex) and the unit h/√s_a uses the rest s_a = s_a/γ; the
# modes are split into k along (fluid frame k/γ) and transverse to the flow.
#
# Run (login node): julia --project=. examples/defaults_helfand_modes.jl nu,hf [nu,hf ...] --v nu,hf [...]
# Writes defaults_helfand_modes.png in SR_FIGDIR and the table to stdout.
using Printf, Statistics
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

const V = 0.8
const GAMMA = 1 / sqrt(1 - V^2)
const TAU = 1.8

function readnu(file)
    out = Dict{String,Vector{Float64}}()
    for l in eachline(file)
        r = split(l)
        isempty(r) && continue
        r[7] == "1" || continue
        out[r[1]] = parse.(Float64, r[2:end])
    end
    return out
end

function readhf(file)
    H = Dict{String,Tuple{Float64,Float64}}()
    hr = [split(l) for l in eachline(file) if !startswith(l, "#")]
    for set in unique(x[1] for x in hr)
        xs = [x for x in hr if x[1] == set && x[2] == "xy"]
        τs = [parse(Float64, x[3]) for x in xs]
        x = xs[argmin(abs.(τs .- TAU))]
        H[set] = (parse(Float64, x[4]), parse(Float64, x[5]))
    end
    return H
end

# one row per set with the viscous step: λ, the unit u, ν0, the modes and Helfand in units of u
function collect_sets(args, moving)
    rows = []
    for a in args
        nf, hf = split(a, ",")
        N = readnu(nf)
        H = readhf(hf)
        for (n, r) in N
            r[5] == 1 && continue                 # nv
            haskey(H, n) || continue
            sa = moving ? r[1] / GAMMA : r[1]
            un = r[3] / sqrt(sa)                  # h/√s_a, for λ
            u = un * sqrt(unitf(n))               # the unit h√⟨v_x²⟩
            ν0 = r[4]
            λ = 1 / ((ν0 / un)^2 * (2 / sqrt(3)) * r[2]^2)
            f = moving ? GAMMA^2 : 1.0
            νH = f * H[n][1] * ν0
            dνH = f * H[n][2] * ν0
            push!(rows, (; name=n, sa, ha=r[2], u, ν0, λ, qh=r[7], box=occursin("box", n),
                         ν=r[8], dν=r[9], νx=length(r) > 9 ? r[10] : NaN, dνx=length(r) > 9 ? r[11] : NaN,
                         νy=length(r) > 9 ? r[12] : NaN, dνy=length(r) > 9 ? r[13] : NaN, νH, dνH))
        end
    end
    return sort(rows; by=r -> (r.λ, r.name))
end

i = findfirst(==("--v"), ARGS)
rest = collect_sets(ARGS[1:(i - 1)], false)
mov = collect_sets(ARGS[(i + 1):end], true)

function report(rows, moving)
    println(moving ? "\n== v = 0.8 (Helfand γ²η_H; modes along k'h = 0.31, transverse 0.52)" : "\n== rest")
    @printf("%-20s %4s %6s %6s %7s | %13s %13s | %13s %8s\n", "set", "h/a", "s_a", "λ", "ν0/u", "modes ν/u",
            moving ? "transv ν/u" : "", "Helfand ν/u", "pull")
    pulls = Float64[]
    for r in rows
        νm, dνm = moving ? (r.νx, r.dνx) : (r.ν, r.dν)
        p = (r.νH - νm) / hypot(r.dνH, dνm)
        r.box || push!(pulls, p)
        @printf("%-20s %4g %6.1f %6.3f %7.3f | %6.3f(%4.0f) %6.3f(%4.0f) | %6.3f(%4.0f) %+8.1f\n", r.name, r.ha, r.sa, r.λ,
                r.ν0 / r.u, νm / r.u, 1000dνm / r.u, moving ? r.νy / r.u : NaN, moving ? 1000r.dνy / r.u : NaN,
                r.νH / r.u, 1000r.dνH / r.u, p)
    end
    @printf("   Helfand − modes (%s): mean pull %+.2f, χ² %.1f for %d\n", moving ? "along" : "k_1", mean(pulls),
            sum(abs2, pulls), length(pulls))
end
report(rest, false)
report(mov, true)

col(r) = r.ha == 2 ? "C3" : (r.sa < 30 ? "C1" : (r.sa > 120 ? "C2" : "C0"))
fig, axs = subplots(2, 2; figsize=(11, 8.5))
for (row, (rows, moving)) in enumerate(((rest, false), (mov, true)))
    ax = axs[row, 1]
    for r in rows
        x = r.λ * (r.box ? 1.1 : 1.0)
        if moving
            ax.errorbar([x / 1.06], [r.νx / r.ν0 - 1], [r.dνx / r.ν0]; fmt=">", color=col(r), mfc="white", ms=6,
                        capsize=2)
            ax.errorbar([x], [r.νy / r.ν0 - 1], [r.dνy / r.ν0]; fmt="^", color=col(r), mfc="white", ms=6, capsize=2)
        else
            ax.errorbar([x / 1.04], [r.ν / r.ν0 - 1], [r.dν / r.ν0]; fmt=r.box ? "*" : "o", color=col(r), ms=r.box ? 9 : 6,
                        capsize=2)
        end
        ax.errorbar([x * 1.06], [r.νH / r.ν0 - 1], [r.dνH / r.ν0]; fmt="D", color=col(r), mfc="white", ms=5, capsize=2)
    end
    ax.axhline(0; color="gray", lw=0.6)
    ax.set_xscale("log")
    ax.set_yscale("symlog"; linthresh=0.3)
    lams = [1, 4, 8, 16, 64, 256] ./ 9
    ax.set_xticks(lams)
    ax.set_xticklabels([string(round(Int, 9l), "/9") for l in lams])
    ax.minorticks_off()
    ax.set_xlabel("\$\\lambda\$")
    ax.set_ylabel("\$\\delta\\eta/\\eta_0\$")
    ax.set_title(moving ? "(c) \$v=0.8\$: the shift" : "(a) rest: the shift")
    # the difference in the unit h/√s_a
    ax = axs[row, 2]
    for r in rows
        νm, dνm = moving ? (r.νx, r.dνx) : (r.ν, r.dν)
        ax.errorbar([r.λ * (r.box ? 1.1 : 1.0)], [(r.νH - νm) / r.u], [hypot(r.dνH, dνm) / r.u]; fmt=r.box ? "*" : (moving ? ">" : "o"),
                    color=col(r), ms=r.box ? 9 : 6, capsize=2)
        moving && ax.errorbar([r.λ * 1.06], [(r.νH - r.νy) / r.u], [hypot(r.dνH, r.dνy) / r.u]; fmt="^", color=col(r),
                              mfc="white", ms=6, capsize=2)
    end
    ax.axhline(0; color="gray", lw=0.6)
    ax.set_xscale("log")
    ax.set_xticks(lams)
    ax.set_xticklabels([string(round(Int, 9l), "/9") for l in lams])
    ax.minorticks_off()
    ax.set_ylim(-0.6, 0.6)
    ax.set_xlabel("\$\\lambda\$")
    ax.set_ylabel(moving ? "\$(\\gamma^2\\eta_H/w-\\nu_{\\rm mode})/\\nu_{\\rm mic}\$" : "\$(\\eta_H/w-\\nu_{k_1})/\\nu_{\\rm mic}\$")
    ax.set_title(moving ? "(d) \$v=0.8\$: Helfand minus modes" : "(b) rest: Helfand minus modes at \$k_1\$")
end
hs = [axs[1, 1].plot([], [], "o"; color="C0")[1], axs[1, 1].plot([], [], "o"; color="C1")[1],
      axs[1, 1].plot([], [], "o"; color="C2")[1], axs[1, 1].plot([], [], "o"; color="C3")[1],
      axs[1, 1].plot([], [], "D"; color="0.3", mfc="white")[1], axs[1, 1].plot([], [], "*"; color="C0", ms=9)[1],
      axs[1, 1].plot([], [], ">"; color="0.3", mfc="white")[1], axs[1, 1].plot([], [], "^"; color="0.3", mfc="white")[1]]
fig.legend(hs, ["\$h/a=3,\\ s_a=60\$", "\$s_a=15\$", "\$s_a=240\$", "\$h/a=2\$", "Helfand", "\$L/h=24\$ (\$k_1h=0.26\$)",
                "\$v=0.8\$, \$k\$ along (\$k'h=0.31\$)", "\$v=0.8\$, \$k\$ transverse"]; loc="lower center", ncol=4, fontsize=9)
fig.tight_layout(; rect=(0, 0.07, 1, 1))
fig.savefig(figpath("defaults_helfand_modes.png"); dpi=200)
println("wrote ", figpath("defaults_helfand_modes.png"))
