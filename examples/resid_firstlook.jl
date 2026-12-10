# resid_firstlook.jl — docs/residual_plan.tex, "The first look at A": the sets at N = 1, 4, 16
# residual sweeps per step side by side.
#
# For each set and the three smallest k (along x and y, averaged):
#   the fitted damping of the shear mode Γ_T and of the sound modes Γ_L (the mean of the two
#   branches), as in defaults_cross.jl (the projection on the exact mode, the window
#   |c/c(0)| > 0.25, jackknife over the runs);
#   the viscosities ν_T = Γ_T/q² and ν_L = 2Γ_L/q² in units of ν_mic = h√⟨v_x²⟩, of the entropy
#   spacing ℓ_S and of the input ν_0; the ratio Γ_L/Γ_T.
# From the run records: the acceptances of the two sweeps, KE/eq, the wall time of the run
# and of the stochastic step.
#
# Figure (SR_FIGDIR/resid_firstlook_k1.png): the projections at k_1 along x, demodulated by
# the exact frequency, one panel per mode, the sets in colours; the fit (dashed) and the
# input e^{−Γ_exact τ} (black dotted).  With RF_HELFAND=<helfand.txt of helfand_analysis.jl>
# a fourth panel: η_H/η_0 (channel xy) against the lag τ.
#
# Run (login node): julia --project=. examples/resid_firstlook.jl ROOT
#   ROOT holds the sets (links) named in RF_SETS (default rs_n1,rsA_n4,rsA_n16);
#   RF_UNIT=set:s_a⟨v_x²⟩,...  the variance of a set without part_MSDx (else measured).
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using StaticArrays, Printf, LinearAlgebra, TOML, HDF5, Statistics
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "RF_SETS", "rs_n1,rsA_n4,rsA_n16"), ","))
const MODES = (:shear, :sound_plus, :sound_minus)
const WCUT = 0.25
const UNITS = Dict(String(split(p, ":")[1]) => parse(Float64, split(p, ":")[2])
                   for p in split(get(ENV, "RF_UNIT", ""), ",") if !isempty(p))

slope(x, z) = (xm = mean(x); sum((x .- xm) .* (z .- mean(z))) / sum(abs2, x .- xm))
function jsamples(f, Cs)
    n = length(Cs)
    tot = sum(Cs)
    return f(tot / n), [f((tot - Cs[i]) / (n - 1)) for i in 1:n]
end
jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))

# s_a⟨v_x²⟩ at t → 0 from part_MSDx (linear in the first two records of MSD/t²)
function variance(set, fs)
    haskey(UNITS, set) && return UNITS[set]
    a1 = Float64[]
    a2 = Float64[]
    t1 = t2 = 0.0
    for f in fs
        h5open(f) do g
            haskey(g, "part_MSDx") || error("$set: no part_MSDx; give RF_UNIT=$set:<value>")
            t = read(g["part_t"])
            m = read(g["part_MSDx"])
            i = findfirst(>(0), t)
            t1, t2 = t[i], t[i + 1]
            push!(a1, m[i] / t1^2)
            push!(a2, m[i + 1] / t2^2)
        end
    end
    return (t2 * mean(a1) - t1 * mean(a2)) / (t2 - t1)
end

# the records of a set: labels, acceptances, cost
function records(d)
    fs = [f for f in readdir(d; join=true)
          if endswith(f, ".toml") && startswith(basename(f), "equilibrium_")]
    ts = filter(t -> get(t["outcome"], "complete", false), TOML.parsefile.(fs))
    t = ts[1]
    mon(k) = mean([u["outcome"]["monitor"][k] for u in ts])
    out(k) = mean([get(u["outcome"], k, NaN) for u in ts])
    nres = get(get(t["settings"], "SR_RESID_SWEEPS", Dict()), "value", 1)
    nres isa String && (nres = parse(Int, nres))
    return (; n=length(ts), nres, sa=t["numbers"]["derived"]["s_a"],
            ellS_ratio=t["numbers"]["derived"]["ell_over_ellS"],
            acc_stress=mon("acc_stress"), acc_resid=mon("acc_resid"),
            KE=out("KE_over_eq"), wall=out("wall_s"), swall=out("stoch_wall_s"),
            nsteps=t["driver"]["nsteps"])
end

function fits(set)
    r = load_set(set, [set], 0.0, "k", ROOT; strict=false)
    r === nothing && error("$set: no complete runs")
    F = Dict()
    for dir in (:par, :perp), j in 1:3
        c = r.C[(dir, j)]
        kv = SVector{2}(c.k)
        m = bath_modes(r.Trel, 0.0, r.etas, kv)
        B = m.beta
        X(C, a) = [transpose(B[:, a]) * C[:, :, i] * conj(B[:, a]) for i in axes(C, 3)]
        for mn in MODES
            a = mode_index(m, mn)
            y = X(c.C, a)
            y = y ./ y[1]
            iend = findfirst(i -> abs(y[i]) < WCUT, eachindex(y))
            it = 2:(iend === nothing ? length(y) : iend - 1)
            τ = c.τ[it]
            fΓ(C) = (P = X(C, a); -slope(τ, log.(abs.(P[it] ./ P[1]))))
            fΩ(C) = (P = X(C, a); -slope(τ, unwrap(angle.(P[it] ./ P[1]))))
            Γ, Γs = jsamples(fΓ, c.Cs)
            Ω, _ = jsamples(fΩ, c.Cs)
            F[(dir, j, mn)] = (; q=norm(kv), Γ, Γs, Ω, ω=m.omega[a], τ=c.τ, y, it)
        end
    end
    return r, F
end

# the jackknife samples of a combination g(Γ_shear, Γ_sound) over par and perp at k_j
function combo(F, j, g)
    val(d, mn) = F[(d, j, mn)].Γ
    smp(d, mn) = F[(d, j, mn)].Γs
    gL(d, s) = (s(d, :sound_plus) .+ s(d, :sound_minus)) ./ 2
    v = mean(g(val(d, :shear), gL(d, val), F[(d, j, :shear)].q) for d in (:par, :perp))
    vs = mean(g.(smp(d, :shear), gL(d, smp), F[(d, j, :shear)].q) for d in (:par, :perp))
    return v, jerr(vs)
end

res = []
for set in SETS
    d = joinpath(ROOT, set)
    rec = records(d)
    h5s = [f for f in readdir(d; join=true) if endswith(f, ".h5")]
    vx = variance(set, h5s)
    r, F = fits(set)
    h = r.h
    nu0 = r.etas / r.Trel
    numic = h * sqrt(vx / rec.sa)
    ellS = nu0 / rec.ellS_ratio
    push!(res, (; set, rec, vx, r, F, h, nu0, numic, ellS))
end

println("\n== the first look at A (docs/residual_plan.tex): eta/s = 0.125, s_a = 60, h/a = 3, L/h = 12")
for x in res
    (; set, rec, vx, nu0, numic, ellS) = x
    @printf("\n%-10s N = %2d  %2d runs  s_a<v_x^2> = %.3f  nu_mic = %.5f  ell_S = %.5f  nu0 = %.5f  (nu0/nu_mic = %.3f, nu0/ell_S = %.3f)\n",
            set, rec.nres, rec.n, vx, numic, ellS, nu0, nu0 / numic, nu0 / ellS)
    @printf("   acc stress %.4f  resid %.4f   KE/eq %.4f   wall %.0f s, stochastic step %.0f s (%.2f ms per step)\n",
            rec.acc_stress, rec.acc_resid, rec.KE, rec.wall, rec.swall, 1e3 * rec.swall / rec.nsteps)
    for j in 1:3
        q = (x.F[(:par, j, :shear)].q + x.F[(:perp, j, :shear)].q) / 2
        νT, dT = combo(x.F, j, (gT, gL, q) -> gT / q^2)
        νL, dL = combo(x.F, j, (gT, gL, q) -> 2gL / q^2)
        ρ, dρ = combo(x.F, j, (gT, gL, q) -> gL / gT)
        @printf("   qh = %.2f  nu_T: %.3f(%2.0f) nu_mic  %.3f(%2.0f) ell_S  %.2f(%2.0f) nu0 | nu_L = 2Gamma_L/q^2: %.3f(%2.0f) nu_mic  %.3f(%2.0f) ell_S  %.2f(%2.0f) nu0 | Gamma_L/Gamma_T %.3f(%2.0f)\n",
                q * x.h, νT / numic, 1e3dT / numic, νT / ellS, 1e3dT / ellS, νT / nu0, 1e2dT / nu0,
                νL / numic, 1e3dL / numic, νL / ellS, 1e3dL / ellS, νL / nu0, 1e2dL / nu0, ρ, 1e3dρ)
    end
end

# ── the figure ───────────────────────────────────────────────────────────────
include(joinpath(@__DIR__, "plotsetup.jl"))
cols = ["C0", "C1", "C3", "C2", "C4"]
const HF = get(ENV, "RF_HELFAND", "")
fig, axs = subplots(1, isempty(HF) ? 3 : 4; figsize=(isempty(HF) ? 11 : 14.5, 3.6))
for (p, mn) in enumerate(MODES)
    ax = axs[p]
    for (i, x) in enumerate(res)
        f = x.F[(:par, 1, mn)]
        dem = real.(f.y .* exp.(1im * real(f.ω) .* f.τ))
        n = min(length(f.τ), something(findfirst(>(3 * f.τ[f.it[end]]), f.τ), length(f.τ)))
        ax.plot(f.τ[1:n], dem[1:n]; color=cols[i], lw=1.2,
                label=@sprintf("N = %d", x.rec.nres))
        ax.plot(f.τ[1:n], exp.(-f.Γ .* f.τ[1:n]); color=cols[i], ls="--", lw=1)
        i == 1 && ax.plot(f.τ[1:n], exp.(imag(f.ω) .* f.τ[1:n]); color="k", ls=":", lw=1.2,
                          label="input")
    end
    ax.axhline(WCUT; color="0.6", lw=0.6)
    ax.axhline(0; color="0.8", lw=0.6)
    ax.set_xlabel(L"$\tau$")
    ax.set_title(Dict(:shear => "shear", :sound_plus => "sound +", :sound_minus => "sound −")[mn] *
                 @sprintf(", \$k_1h = %.2f\$", res[1].F[(:par, 1, mn)].q * res[1].h))
    p == 1 && ax.set_ylabel("projection, demodulated")
    p == 3 && isempty(HF) && ax.legend(; loc="upper left", bbox_to_anchor=(1.02, 1))
end
if !isempty(HF)
    ax = axs[4]
    rows = [split(l) for l in eachline(HF) if !startswith(l, "#")]
    for (i, x) in enumerate(res)
        r = [l for l in rows if l[1] == x.set && l[2] == "xy"]
        τ = [parse(Float64, l[3]) for l in r]
        y = [parse(Float64, l[4]) for l in r]
        e = [parse(Float64, l[5]) for l in r]
        ax.errorbar(τ, y; yerr=e, color=cols[i], marker="o", ms=3, lw=1, capsize=2,
                    label=@sprintf("N = %d", x.rec.nres))
    end
    ax.axhline(1; color="k", ls=":", lw=1.2, label="input")
    ax.set_xscale("log")
    ax.set_ylim(0, 4)
    ax.set_xlabel(L"$\tau$")
    ax.set_ylabel(L"$\eta_H/\eta_0$")
    ax.set_title(L"Helfand moment, $k \to 0$")
    ax.legend(; loc="upper left", bbox_to_anchor=(1.02, 1))
end
tight_layout()
out = figpath("resid_firstlook_k1.png")
savefig(out; dpi=200)
println("\nwrote ", out)
