# sstar_redraw_mean.jl — the one-step test of the redraw's mean (docs/short_star.tex): from the
# uniform state with a longitudinal wave m_x = V_c 10⁻³ sin(kx) on frozen positions, the mean of
# the redraw, each anchor in turn replacing the residual of its members about their linear fit by
# its mean, zero (u_c → fit_c): the four-member redraw K times per anchor (four members drawn at
# random from the star), or the full star once.  The fraction δ of the wave's projection removed
# in one sweep (every anchor), then the state put back; against the viscous damping of one step,
# ν k² Δt, at the step of a stochastic run, Δt = compute_dt(:viscous)/2 (as S2).  Each redraw is
# accepted with its own probability (0.5–0.8), so the damping of the stochastic redraw is about
# the acceptance times this.
#
# Settings: RR_POS = poisson (default) | lattice; RR_N realizations (10).
# Writes sstar_redraw_mean_<pos>.txt (case realization delta delta_over_visc) to SR_FIGDIR.
using StaticArrays, LinearAlgebra, Printf, Random, Statistics
haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
const S = StochSPH

const L = 36.0
const k = 2π / L
const NU = 0.25                               # ν = (η/s)/T_rel = 0.5/2
const POS = get(ENV, "RR_POS", "poisson")
const NR = parse(Int, get(ENV, "RR_N", "10"))
wave(x) = SVector(1e-3 * sin(k * x[1]), 0.0)

eos = conformal_eos(2; η_by_s=0.5)
params, ps, cl, eos = setup_ic(3.0, 3.0, eos, (x, y) -> 4.0, (x, y) -> wave((x, y)); L,
                               lattice=:hex, phys_dim=2)
particle_volumes!(ps, params, cl)
update_thermodynamics!(ps, eos)
const DT = 0.5 * compute_dt(ps, params, eos; mode=:viscous)

function wavestate!()
    particle_volumes!(ps, params, cl)
    for p in ps
        p.s = 4.0 * p.V
        p.m = p.V * wave(p.x)
    end
    update_thermodynamics!(ps, eos)
end

# the residual of the members `sel` of star st set to zero (u → its linear fit over them)
function tofit!(u, st, sel, V)
    p = st.p[sel]
    r = st.r[sel]
    Gi = S.sstar_Gi(r, V, p)
    Gi === nothing && return
    Θ = zero(SMatrix{3,3,Float64})
    for (j, c) in enumerate(p)
        Θ += u[c] * SVector(1.0, r[j]...)'
    end
    ΘGi = Θ * Gi
    for (j, c) in enumerate(p)
        u[c] = V[c] * (ΘGi * SVector(1.0, r[j]...))
    end
end

io = open(joinpath(get(ENV, "SR_FIGDIR", pwd()), "sstar_redraw_mean_$POS.txt"), "w")
println(io, "case realization delta delta_over_visc")
rng = Xoshiro(11)
res = Dict{String,Vector{Float64}}()
for n in 1:NR
    if POS == "poisson"
        for p in ps
            p.x = SVector(rand(rng) * params.L[1], rand(rng) * params.L[2])
        end
        rebuild_cell_list!(cl, ps)
    end
    for (w, R) in (("kernel", "2.0"), ("flat", "1.5"))
        ENV["SR_SSTAR_WEIGHT"] = w
        ENV["SR_SSTAR_R"] = R
        wavestate!()
        V = [p.V for p in ps]
        stars = S.build_sstars(ps, params, cl, V)
        u0 = [SVector(S.particle_energy(p, eos), p.m[1], p.m[2]) for p in ps]
        proj(u) = sum(u[c][2] * sin(k * ps[c].x[1]) for c in eachindex(ps))
        c0 = proj(u0)
        for K in (0, 1, 3, 13, 50)            # K = 0: the full star once
            u = copy(u0)
            for a in randperm(rng, length(ps))
                st = stars[a]
                length(st.p) >= 4 || continue
                if K == 0
                    tofit!(u, st, 1:length(st.p), V)
                else
                    for _ in 1:K
                        tofit!(u, st, randperm(rng, length(st.p))[1:4], V)
                    end
                end
            end
            δ = 1 - proj(u) / c0
            ratio = δ / (NU * k^2 * DT)
            lab = "$(w)_$(R)a_" * (K == 0 ? "full" : "K$K")
            push!(get!(res, lab, Float64[]), ratio)
            println(io, "$lab $n $δ $ratio")
        end
    end
    flush(io)
end
close(io)
@printf("Δt = %.4f, ν k² Δt = %.3e\n", DT, NU * k^2 * DT)
for lab in sort(collect(keys(res)))
    x = res[lab]
    @printf("%-20s mean of the redraw / viscous damping per step: %.3f ± %.3f\n", lab, mean(x),
            std(x) / sqrt(length(x)))
end
