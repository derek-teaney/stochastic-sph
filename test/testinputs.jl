# testinputs.jl — the inputs of a run (docs/inputs_plan.tex): η/s, ζ/s, σ and the
# temperature as SR_TRELH = T_rel,0 h or SR_SREL0HD = s_rel,0 h^d (src/sph.jl, run_fluid).
#
#   1. the default: s_rel,0 h² = 2500 gives s_rel,0 = 10⁶ exactly at h = 0.05;
#   2. the two routes of the temperature describe the same state;
#   3. σ scaling: at fixed s_rel,0 and η/s, σ → λσ gives T_rel → λ^(−1/d) T_rel and
#      ν → λ^(1/d) ν;
#   4. the numbers: λ = 1/(σ (η/s)^d), ℓ = ν, the labels ℓ/h, λ, h/a, L/h and the helper
#      labels_to_inputs (docs/defaults_plan.tex), the three groups printed;
#   5. the settings stop: both temperature inputs, a retired name;
#   6. the unit of length: equilibrium.jl at h = 0.05 and at h = 0.1, with L and t_end
#      doubled and the same T_rel,0 h, gives the same dimensionless run.
#
# Run:  julia --project test/testinputs.jl
using HDF5, Printf
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH

function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || error(msg)
end
rel(a, b) = abs(a / b - 1)

# run_fluid reads the settings from ENV: each case sets them and clears them after
function with_env(f, pairs...)
    for (k, v) in pairs
        ENV[k] = v
    end
    try
        return f()
    finally
        for (k, _) in pairs
            delete!(ENV, k)
        end
    end
end

println("1. the default temperature")
let f = run_fluid(; d=2, h=0.05, η_by_s=0.2)
    check(f.srel0 === 1e6, "s_rel,0 = 10⁶ exactly (got $(f.srel0))")
    check(f.Trel0 == StochSPH.trel_of_srel(f.eos, 1e6), "T_rel,0 from the EOS")
end

println("2. the two routes")
for (σ, cs2) in ((1.0, nothing), (1.5, nothing), (1.0, 0.25), (2.3, 1 / 3))
    a = with_env("SR_SREL0HD" => "249.425") do
        run_fluid(; d=2, h=0.05, cs2, σ, η_by_s=0.2)
    end
    # off conformal the scale too (in the first route it is the run's own state)
    env = ["SR_TRELH" => repr(a.Trel0 * 0.05)]
    cs2 === nothing || push!(env, "SR_EOS_LAMBDAH" => repr(a.eos.Λ * 0.05))
    b = with_env(env...) do
        run_fluid(; d=2, h=0.05, cs2, σ, η_by_s=0.2)
    end
    check(rel(a.srel0, b.srel0) < 1e-13 && rel(a.Trel0, b.Trel0) < 1e-13,
          "σ = $σ, c_s² = $(cs2 === nothing ? "1/2 (conformal)" : cs2): s_rel,0 $(a.srel0) and $(b.srel0)")
end

println("3. σ scaling")
for λ in (1.5, 3.0)
    a = run_fluid(; d=2, h=0.05, σ=1.0, η_by_s=0.2)
    b = run_fluid(; d=2, h=0.05, σ=λ, η_by_s=0.2)
    νa = eta_by_s(a.eos) / a.Trel0
    νb = eta_by_s(b.eos) / b.Trel0
    check(rel(b.Trel0, λ^(-1 / 2) * a.Trel0) < 1e-13 && rel(νb, λ^(1 / 2) * νa) < 1e-13,
          "λ = $λ: T_rel × λ^(−1/2), ν × λ^(1/2)")
end

println("4. the numbers and the labels (docs/defaults_plan.tex)")
let eos = conformal_eos(2; σ=1.5, η_by_s=0.2, ζ_by_s=0.1)
    check(rel(noise_lambda(eos), 1 / (1.5 * 0.04)) < 1e-15, "λ = 1/(σ (η/s)^d)")
    check(rel(noise_ratio(eos), noise_lambda(eos)^(-1 / 2)) < 1e-15, "ℓ/ℓ_S = λ^(−1/d)")
    check(rel(g_eff(eos), 1.5 / (3 * 1.2020569031595942 / (2π))) < 1e-15, "g_eff = σ/σ₁, σ₁(2) = 3ζ(3)/2π")
    check(rel(loop_shear(eos), noise_lambda(eos) / 16π) < 1e-15, "loop parameter λ/16π at d = 2")
end
# the labels of the centre of stage 3: ℓ/h = 0.06, λ = 4/9, h/a = 3, σ = 9
let lab = labels_to_inputs(; ell_h=0.06, lambda=4 / 9, h_a=3)
    check(rel(lab.eta_by_s, 0.5) < 1e-15 && rel(lab.Trel0_h, 0.5 / 0.06) < 1e-15 &&
          rel(lab.srel0_hd, 9 * (0.5 / 0.06)^2) < 1e-15, "labels → η/s = 0.5, T_rel,0 h = 8.33, s_rel,0 h² = σ (T h)²")
    check(round(lab.s_a) == 60, "s_a = 60 (got $(lab.s_a))")
    check(rel(lab.s_a * (4 / 9) * 0.06^2 * (2 / sqrt(3) * 9), 1) < 1e-13, "s_a λ (ℓ/h)² n h² = 1")
    # and back: the run made from these inputs has the labels
    f = with_env("SR_TRELH" => repr(lab.Trel0_h)) do
        run_fluid(; d=2, h=0.05, σ=lab.sigma, η_by_s=lab.eta_by_s)
    end
    h = 0.05
    a = h / 3
    params = (h=h, a=a, vol=sqrt(3) / 2 * a^2, L=[0.6, 0.6], kernel=StochSPH.WendlandC2_2D())
    nb = run_numbers(params, f.eos; srel0=f.srel0, Trel0=f.Trel0, stochastic=true, k=2π / 0.6)
    check(rel(nb.cutoff.ell_over_h, 0.06) < 1e-13 && rel(nb.fluid.lambda, 4 / 9) < 1e-13 &&
          rel(nb.cutoff.h_over_a, 3) < 1e-13 && rel(nb.cutoff.L_over_h, 12) < 1e-13,
          "the record has ℓ/h = 0.06, λ = 4/9, h/a = 3, L/h = 12")
    check(nb.fluid.ell * f.Trel0 == f.eos.ηs, "ℓ/ℓ_T = η/s exactly (ℓ = ν, no 1/c_s)")
    check(rel(nb.derived.s_a, lab.s_a) < 1e-13, "s_a of the record = s_a of the labels")
    check(rel(nb.cutoff.kell, 2π / 0.6 * nb.fluid.ell) < 1e-15 && haskey(nb.derived, :kellS),
          "kℓ (cutoff) and kℓ_S (derived) for a wave")
    out = sprint(print_numbers, nb)
    check(startswith(out, "fluid") && occursin("\ncutoff", out) && occursin("\nderived", out) &&
          !occursin("not used", out), "printed in three groups: fluid, cutoff, derived")
    det = run_numbers(params, f.eos; srel0=f.srel0, Trel0=f.Trel0, stochastic=false)
    check(occursin("not used", sprint(print_numbers, det)), "a deterministic run marks λ, s_a, the loop not used")
end

println("5. the settings stop")
let err = try
        with_env("SR_TRELH" => "50", "SR_SREL0HD" => "2500") do
            run_fluid(; d=2, h=0.05, η_by_s=0.2)
        end
        ""
    catch e
        sprint(showerror, e)
    end
    check(occursin("both set", err), "SR_TRELH and SR_SREL0HD together stop")
end
jl = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())`
load = joinpath(@__DIR__, "..", "src", "load.jl")
for (name, value) in (("SR_SREL0", "1e6"), ("SR_ETAHAT", "0.35"), ("SR_EOS_SLAMBDA", "1"))
    err = IOBuffer()
    p = run(pipeline(ignorestatus(addenv(`$jl -e "include(\"$load\")"`, name => value));
                     stdout=devnull, stderr=err))
    msg = String(take!(err))
    check(p.exitcode != 0 && occursin("$name is retired", msg) && occursin("2026-12-06", msg),
          "$name stops with its conversion")
end

println("6. the unit of length")
drv = joinpath(@__DIR__, "..", "examples", "equilibrium.jl")
root = mktempdir(get(ENV, "SR_TMP", tempdir()))
# the same run in units of h: L/h = 12, T_rel,0 h = 15.8 (s_a ≈ 54), t_end in units of h
function drive(h, out)
    args = [string(12h), "2.0", string(4h), "1", "2", "unit"]   # L h/a t_end nreal rec_every tag
    run(addenv(`$jl -t 2 $drv $args`, "SR_OUTDIR" => out, "SR_H" => string(h),
               "SR_TRELH" => "15.8", "SR_START" => "hot"))
    return joinpath(out, "equilibrium_unit_r1.h5")
end
fa = drive(0.05, joinpath(root, "a"))
fb = drive(0.1, joinpath(root, "b"))
h5open(fa) do a
    h5open(fb) do b
        check(read(attributes(a)["nsteps"]) == read(attributes(b)["nsteps"]), "the same number of steps")
        check(read(attributes(a)["N"]) == read(attributes(b)["N"]), "the same number of particles")
        for k in ("H", "KE")
            x, y = read(a[k]), read(b[k])
            check(maximum(abs.(x .- y)) < 1e-6 * max(1, maximum(abs.(x))),
                  "the dimensionless record $k agrees (max |Δ| = $(maximum(abs.(x .- y))))")
        end
        x, y = read(attributes(a)["acc"]), read(attributes(b)["acc"])
        check(maximum(abs.(x .- y)) < 1e-6, "the acceptances agree ($x, $y)")
    end
end
println("all passed")
