# eres_det.jl — stage E1 of docs/energy_residual.tex: the deterministic energy residual alone
# (no ideal step, no viscous step) on the hexagonal lattice at rest.
#
# Run:  julia --project=. examples/eres_det.jl <test> [h_e/h]
#   noise     random entropies in the centre of an L/h = 24 box: ΣE, Σ x E, Σs, m, x, and
#             the variance of β⁰ against γ_E t (ERES_SEED: another realization)
#   wave      δs/s = ε cos(k x) at n = 1..8 in an L/h = 24 box: the amplitude of β⁰ against
#             γ_E t
#   gradient  β⁰ a triangle wave in x (kinks at L/4, 3L/4): δE of one step against x, and
#             the profile after many steps
#
# The fluid of set D (docs/residual_plan.tex): h/a = 3, T_rel h = 8.333, σ = 9 at the tree
# level, s_a = 60.1, t_mic = h √s_a; h = 1.  The strength is ERES_GTMIC = γ_E t_mic
# (default 1) and γ_E Δt is ERES_GDT (default 0.1).
#
# Writes eres_<test>_he<h_e/h>.txt into SR_OUTDIR (default pwd()).
ENV["SPH_RENORM"] = get(ENV, "SPH_RENORM", "0")
using StaticArrays, LinearAlgebra, Random, Printf
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH
using .StochSPH: minimum_image, srel_of_trel, eres_stars, eres_grad, eres_K

const TEST = ARGS[1]
const HEH = length(ARGS) > 1 ? parse(Float64, ARGS[2]) : 1.0
const GTMIC = parse(Float64, get(ENV, "ERES_GTMIC", "1.0"))
const GDT = parse(Float64, get(ENV, "ERES_GDT", "0.1"))
const OUT = abspath(get(ENV, "SR_OUTDIR", pwd()))
const HA = 3.0
const TRELH = 8.333333333333334
const SIGMA = 9.0

eos = conformal_eos(2; σ=SIGMA, η_by_s=0.125)

function lattice(Lh, Tfun)
    sfun = (x, y) -> srel_of_trel(eos, Tfun(x, y))
    params, ps, cl, eos2 = setup_ic(1.0, HA, eos, sfun, (x, y) -> SVector(0.0, 0.0);
                                    L=Lh, lattice=:hex, phys_dim=2)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return params, ps, cl
end

# s_a and t_mic of the uniform state
function units(ps)
    sa = sum(p.s for p in ps) / length(ps)
    return sa, sqrt(sa)            # t_mic = h √s_a with h = 1
end

open_out(name) = open(joinpath(OUT, name), "w")

function run_noise()
    seed = parse(Int, get(ENV, "ERES_SEED", "7"))
    rng = Xoshiro(seed)
    params, ps, cl = lattice(24.0, (x, y) -> TRELH)
    sa, tmic = units(ps)
    γE = GTMIC / tmic
    dt = GDT / γE
    he = HEH * params.h
    xc = params.L / 2

    # noise δs/s = 1e-3 in the centre, |u| < L/2 − 4h, so that Σ x E is defined
    for p in ps
        u = minimum_image(p.x - xc, params.L)
        maximum(abs.(u)) < params.L[1] / 2 - 4 && (p.s *= 1 + 1e-3 * randn(rng))
    end
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    x0 = [p.x for p in ps]
    m0 = [p.m for p in ps]
    u0 = [minimum_image(p.x - xc, params.L) for p in ps]

    name = haskey(ENV, "ERES_SEED") ? @sprintf("eres_noise_he%.2f_s%d.txt", HEH, seed) :
           @sprintf("eres_noise_he%.2f.txt", HEH)
    f = open_out(name)
    @printf(f, "# noise: N=%d L/h=24 h/a=%g s_a=%.4f t_mic=%.6f gamma_E t_mic=%g gamma_E dt=%g h_e/h=%g\n",
            params.N, HA, sa, tmic, GTMIC, GDT, HEH)
    println(f, "# gEt  t/tmic  varbeta  sumE  sumxE_x  sumxE_y  sums  K_E  maxdm  maxdx")
    E0 = sum(p.H for p in ps)
    nsteps = round(Int, 20 / GDT)
    for n in 0:nsteps
        if n > 0
            energy_residual_step!(ps, params, cl, dt, eos; γE, he)
        end
        if n % max(1, nsteps ÷ 200) == 0
            β = [1 / p.T for p in ps]
            βm = sum(β) / length(β)
            var = sum(abs2, β .- βm) / length(β) / βm^2
            sE = sum(p.H for p in ps)
            dip = sum(ps[c].H * u0[c] for c in eachindex(ps))
            ss = sum(p.s for p in ps)
            st = eres_stars(ps, params, cl, eos, γE, he)
            K = eres_K(st, β)
            dm = maximum(norm(ps[c].m - m0[c]) for c in eachindex(ps))
            dx = maximum(norm(ps[c].x - x0[c]) for c in eachindex(ps))
            @printf(f, "%.6f %.6f %.10e %.16e %.16e %.16e %.16e %.6e %.3e %.3e\n",
                    n * dt * γE, n * dt / tmic, var, sE, dip[1], dip[2], ss, K, dm, dx)
        end
    end
    close(f)
end

function run_wave()
    f = open_out(@sprintf("eres_wave_he%.2f.txt", HEH))
    Lh = 24.0
    for nk in (1, 2, 3, 4, 6, 8)
        k = 2π * nk / Lh
        params, ps, cl = lattice(Lh, (x, y) -> TRELH)
        k = 2π * nk / params.L[1]
        for p in ps
            p.s *= 1 + 1e-4 * cos(k * p.x[1])
        end
        particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
        sa, tmic = units(ps)
        γE = GTMIC / tmic
        dt = GDT / γE
        he = HEH * params.h
        nsteps = round(Int, (nk <= 2 ? 200 : 40) / GDT)
        @printf(f, "# wave n=%d kh=%.6f N=%d s_a=%.4f t_mic=%.6f gamma_E t_mic=%g gamma_E dt=%g h_e/h=%g\n",
                nk, k, params.N, sa, tmic, GTMIC, GDT, HEH)
        cs = [cos(k * p.x[1]) for p in ps]
        for n in 0:nsteps
            n > 0 && energy_residual_step!(ps, params, cl, dt, eos; γE, he)
            if n % max(1, nsteps ÷ 100) == 0
                β = [1 / p.T for p in ps]
                A = sum(β .* cs) / sum(abs2, cs)
                @printf(f, "%d %.6f %.6f %.12e\n", nk, n * dt * γE, n * dt / tmic, A)
            end
        end
        flush(f)
    end
    close(f)
end

function run_gradient()
    Lh = 24.0
    tri(x, L) = x < L / 4 ? x : x < 3L / 4 ? L / 2 - x : x - L
    params, ps, cl = lattice(Lh, (x, y) -> TRELH / (1 + 0.002 * tri(x, Lh)))
    sa, tmic = units(ps)
    γE = GTMIC / tmic
    dt = GDT / γE
    he = HEH * params.h
    f = open_out(@sprintf("eres_gradient_he%.2f.txt", HEH))
    @printf(f, "# gradient: N=%d L/h=%g s_a=%.4f t_mic=%.6f gamma_E t_mic=%g gamma_E dt=%g h_e/h=%g kinks at L/4, 3L/4\n",
            params.N, params.L[1], sa, tmic, GTMIC, GDT, HEH)
    println(f, "# gEt  x  beta0  dE/(dt gamma_E C T^2 beta0)  (one row per particle, at gEt = 0, 1, 10, 100)")
    E = [p.H for p in ps]
    nsteps = round(Int, 100 / GDT)
    for n in 0:nsteps
        if n in (0, round(Int, 1 / GDT), round(Int, 10 / GDT), nsteps)
            β = [1 / p.T for p in ps]
            st = eres_stars(ps, params, cl, eos, γE, he)
            g = eres_grad(st, β, length(ps))
            ct2 = StochSPH.eres_curvature(ps[1].H, ps[1].m, ps[1].V, eos)
            for c in eachindex(ps)
                @printf(f, "%.3f %.6f %.12e %.6e\n", n * dt * γE, ps[c].x[1], β[c],
                        g[c] / (γE * ct2 * β[c]))
            end
        end
        n < nsteps && energy_residual_step!(ps, params, cl, dt, eos; γE, he)
    end
    close(f)
end

mkpath(OUT)
TEST == "noise" ? run_noise() : TEST == "wave" ? run_wave() :
TEST == "gradient" ? run_gradient() : error("test: noise, wave or gradient")
println("done: $TEST h_e/h = $HEH")
