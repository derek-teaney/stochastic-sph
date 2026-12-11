# helfand_analysis.jl — the viscosity from the accumulated Helfand moment (docs/kernel_dynamics.tex,
# "The reruns: the Helfand moment and nv at one Δt", fig:anisohelfand and the η_H table).
#
# Reads:  the HDF5 files of an equilibrium.jl campaign run with SR_RECORD_T=1, one directory per
#         set under ROOT (default $SCRATCH/sph/kernel_aniso2, job 62560149, code ef2f3c2).  Uses
#         rows 9:12 of HG, the moment G^ij accumulated in the steps (RunState.G: the kinetic flux
#         Σ Δx^i m^j, the pair virial of the forces, Σ r^i δ^j of every accepted stochastic move;
#         minimum-image lever arms), in the order G^xx, G^xy, G^yx, G^yy; and the attributes
#         N, L, Trel, w, etas, gamma, and t.
# Writes: to stdout the tables below; with HELFAND_OUT=<file> the curves η_H(τ) as text
#         (set channel tau mean err); with HELFAND_FIG=1 the figure aniso_helfand.png in SR_FIGDIR
#         (needs PyPlot: run with --project=., not --project=nersc).
#
# The estimator, per run and per lag τ = L Δt_rec (L in LAGS records):
#   ΔG(t0) = G(t0 + τ) − G(t0) over all overlapping origins t0 (step one record), the first tenth
#   of the run dropped;  η_H(τ) = Var_t0[ΔG] / (2 τ A T_rel), divided by the bare η_0 = (η/s) w/T_rel.
#   The mean increment over the origins is subtracted only where the flux has a deterministic part
#   linear in τ: the trace channel (the mean ⟨T^ii⟩ A τ), and dev in motion (Σ Δx^x m^x ≈ v Δt P^x).
#   Elsewhere (xy, yx; dev at rest) the mean is zero by symmetry and the mean square is used:
#   subtracting a run's own mean biases η_H low by about τ/T (2% at τ = 2, 30% at τ = 30 for
#   T ≈ 90; residual_plan.tex sec:puzzle).  Before 2026-12-11 every channel was centred.
#   No X^i P^j/N correction is applied to rows 9:12 (it was for the state function of rows 1:4).
#   A = L_x L_y, the snapped box (the analysis of 2026-12-03 used N V_1, the SPH volume of particle 1
#   on the lattice, 2.2e-4 smaller); T_rel = the target rest-frame temperature T_rel,0 of the run
#   (record attribute Trel), not a measured one; w the target rest enthalpy.  In motion A is the
#   lab area and T_rel the rest value: η_H(v) = η(k̂ ∥ v)/γ² (kernel_dynamics.tex).
#   Errors: the spread of the per-run η_H over the runs of a set, std/√n (the runs independent).
#
# Channels: xy = G^xy (row 10), yx = G^yx (row 11), dev = (G^xx − G^yy)/2, tr = (G^xx + G^yy)/2.
# For an isotropic fluid xy and dev both give η (in the box they may differ by the shape of the
# axis modes, which enter dev only); tr gives a bulk viscosity ζ_H (Kubo with T^ii/d, d = 2), the
# mean E τ-like drift removed by Var.
#
# Run:  julia --project=nersc examples/helfand_analysis.jl [ROOT]
#       HELFAND_TAU=8 (the LAGS index of the table, default 8: τ = 128 Δt_rec ≈ 2.2)
using HDF5, Printf, Statistics

const ROOT = length(ARGS) >= 1 ? ARGS[1] : joinpath(ENV["SCRATCH"], "sph", "kernel_aniso2")
const LAGS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]   # in records
const CHANNELS = (:xy, :yx, :dev, :tr)
const ITAU = parse(Int, get(ENV, "HELFAND_TAU", "8"))

# the second moment of the increments over lag L; centred: the mean increment removed
function incvar(g, L, centred)
    d = g[(L + 1):end] .- g[1:(end - L)]
    return centred ? var(d) : mean(abs2, d)
end

# the channels with a deterministic drift linear in τ (see the header)
centred(c, γ) = c === :tr || (c === :dev && γ > 1)

function channel(HG, c)
    c === :xy && return HG[10, :]
    c === :yx && return HG[11, :]
    c === :dev && return (HG[9, :] .- HG[12, :]) ./ 2
    return (HG[9, :] .+ HG[12, :]) ./ 2
end

# per run: η_H(τ)/η_0 for each channel at the lags shorter than half the kept record
function run_curves(f)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        L = a("L"); Trel = a("Trel"); w = a("w"); etas = a("etas")
        A = L[1] * L[2]
        η0 = etas * w / Trel
        t = read(g["t"]); drec = t[2] - t[1]
        HG = read(g["HG"])
        size(HG, 1) >= 12 && all(isfinite, HG[10, :]) || error("$f: no accumulated moment (rows 9:12)")
        HG = HG[:, (size(HG, 2) ÷ 10):end]                     # drop the first tenth
        nL = count(l -> l < size(HG, 2) ÷ 2, LAGS)
        γ = haskey(at, "gamma") ? a("gamma") : 1.0
        cur = Dict(c => [incvar(channel(HG, c), LAGS[i], centred(c, γ)) /
                         (2 * LAGS[i] * drec * A * Trel * η0) for i in 1:nL] for c in CHANNELS)
        return (; cur, drec, γ)
    end
end

sets = sort(filter(d -> isdir(joinpath(ROOT, d)) && any(endswith(".h5"), readdir(joinpath(ROOT, d))), readdir(ROOT)))
res = Dict{String,Any}()
for d in sets
    R = [run_curves(f) for f in filter(endswith(".h5"), readdir(joinpath(ROOT, d); join=true))]
    nL = minimum(length(r.cur[:xy]) for r in R)
    st = Dict(c => (m=[mean(r.cur[c][i] for r in R) for i in 1:nL],
                    e=[std([r.cur[c][i] for r in R]) / sqrt(length(R)) for i in 1:nL]) for c in CHANNELS)
    res[d] = (; st, τ=LAGS[1:nL] .* R[1].drec, n=length(R), γ=R[1].γ)
end

println("η_H(τ)/η_0 = Var[ΔG]/(2 τ A T_rel η_0); ROOT = $ROOT")
for c in CHANNELS
    println("\n== channel $c")
    for d in sets
        @printf("%-22s %s\n", "  τ =", join([@sprintf("%11.3f", τ) for τ in res[d].τ], ""))
        s = res[d].st[c]
        @printf("%-22s %s\n", d, join([@sprintf("%7.3f(%3.0f)", s.m[i], 1000 * s.e[i]) for i in eachindex(s.m)], ""))
    end
end

# the lag grid is per set (Δt_rec differs with Δt): the table is at the ITAU-th lag of each set
println("\n== at the lag index $ITAU of each set (its τ printed): η_H/η_0 by channel; dev/xy; γ² η_H(v)/η_H(0) of xy")
ratio(a, ea, b, eb) = (q = a / b; (q, q * hypot(ea / a, eb / b)))
for d in sets
    S = res[d].st
    v(c) = (S[c].m[ITAU], S[c].e[ITAU])
    q, dq = ratio(v(:dev)..., v(:xy)...)
    @printf("%-22s τ=%6.3f  xy %6.3f(%3.0f)  yx %6.3f(%3.0f)  dev %6.3f(%3.0f)  tr %7.4f(%4.0f)   dev/xy %.3f(%2.0f)",
            d, res[d].τ[ITAU], v(:xy)[1], 1000v(:xy)[2], v(:yx)[1], 1000v(:yx)[2], v(:dev)[1], 1000v(:dev)[2],
            v(:tr)[1], 1e4v(:tr)[2], q, 1000dq)
    m = match(r"^(.*)_v([0-9.]+)$", d)
    if m !== nothing && m[2] != "0" && haskey(res, m[1] * "_v0")
        q, dq = ratio(v(:xy)..., res[m[1] * "_v0"].st[:xy].m[ITAU], res[m[1] * "_v0"].st[:xy].e[ITAU])
        @printf("   γ²ratio %.2f(%2.0f)", res[d].γ^2 * q, 100 * res[d].γ^2 * dq)
    end
    println()
end

if haskey(ENV, "HELFAND_OUT")
    open(ENV["HELFAND_OUT"], "w") do io
        println(io, "# set channel tau mean err   (η_H/η_0, helfand_analysis.jl, ROOT = $ROOT)")
        for d in sets, c in CHANNELS, i in eachindex(res[d].τ)
            println(io, "$d $c $(res[d].τ[i]) $(res[d].st[c].m[i]) $(res[d].st[c].e[i])")
        end
    end
end

if get(ENV, "HELFAND_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    cols = Dict(0.0 => "k", 0.6 => "tab:blue", 0.8 => "tab:red")
    lss = Dict("d06h" => "-", "nvd06" => "--", "nhd06" => ":")
    fig, ax = subplots(2, 2; figsize=(10, 7), sharex=true)
    for (i, sa) in enumerate((16, 54)), tag in ("d06h", "nvd06", "nhd06"), v in (0.0, 0.6, 0.8)
        k = "hs$(sa)_k4w_$(tag)_v$(v == 0 ? 0 : v)"; haskey(res, k) || continue
        h = res[k]; h0 = res["hs$(sa)_k4w_$(tag)_v0"]; s = h.st[:xy]; s0 = h0.st[:xy]
        ax[1, i].errorbar(h.τ, s.m, s.e; ls=lss[tag], color=cols[v], capsize=1.5, label="$tag, \$v_0=$v\$")
        if v != 0
            n = min(length(s.m), length(s0.m))
            r = (1 / (1 - v^2)) .* s.m[1:n] ./ s0.m[1:n]
            dr = r .* hypot.(s.e[1:n] ./ s.m[1:n], s0.e[1:n] ./ s0.m[1:n])
            ax[2, i].errorbar(h.τ[1:n], r, dr; ls=lss[tag], color=cols[v], capsize=1.5, label="$tag, \$v_0=$v\$")
        end
        ax[2, i].axhline(1; color="gray", lw=0.8)
        ax[1, i].set_xscale("log"); ax[1, i].set_title("\$s_a=$sa\$"; fontsize=10)
        ax[2, i].set_xlabel("\$\\tau\$"); ax[2, i].set_ylim(0, 2)
    end
    ax[1, 1].set_ylabel("\$\\eta_H=\\langle(\\Delta G^{xy})^2\\rangle/(2\\tau A T_{\\rm rest}\\eta_0)\$")
    ax[2, 1].set_ylabel("\$\\gamma^2\\,\\eta_H(v_0)/\\eta_H(0)\$")
    ax[1, 2].legend(; fontsize=7, ncol=2); ax[2, 2].legend(; fontsize=7)
    fig.tight_layout(); fig.savefig(figpath("aniso_helfand.png"); dpi=200)
end
