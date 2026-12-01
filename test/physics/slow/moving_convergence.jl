# moving_convergence.jl — the convergence in kh of the waves of the moving fluid to the exact
# linearized modes (docs/gravity.tex, sec:movingc4, Tab. tab:movingc4).  Slow (about 25 min
# on a node), so not in every gate: test/run.sh slow, before a merge.
#
# d = 2, η/s = 0.02, h/a = 3, Wendland C4 on the lattice, the exact start and projection, v =
# 0.8, kh = 0.5 and 0.35, the run lengths of the C4 campaign (3 e-folds of the shear, 6
# periods of sound with the flow, 2 of the others).  Refining kh at fixed h/a refines the wave
# against the kernel, not the lattice against the kernel.  Checked:
#   shear transverse to the flow, sound with and transverse to the flow: |Γ/Γ_exact − 1|
#     drops by a factor below 0.65 from kh 0.5 to 0.35 (an O(kh²) error gives 0.49; the
#     campaign 0.54, 0.50, 0.48);
#   sound against the flow: its error in ω drops by a factor below 0.9 (campaign 0.80), its
#     damping to 1% at kh = 0.35 (campaign 0.997);
#   shear along the flow: Γ/Γ_exact the same at both kh to 0.5% (campaign 0.9757, 0.9755),
#     an offset of the kernel on the lattice at this h/a, not a long-wavelength error.

include(joinpath(@__DIR__, "..", "lib", "waves.jl"))

const C4 = ["SPH_KERNEL" => "wc4", "SPH_POSITIONAL" => "0"]
const KHS = (0.5, 0.35)

# (name, kind, nx, ny, branch, periods)
waves = [("shear along", :shear, 1, 0, 1, 3.0), ("shear transverse", :shear, 0, 1, 1, 3.0),
         ("sound with", :sound, 1, 0, 1, 6.0), ("sound against", :sound, 1, 0, -1, 2.0),
         ("sound transverse", :sound, 0, 1, 1, 2.0)]
jobs = [(w, kh) for w in waves for kh in KHS]
rs = Vector{Any}(undef, length(jobs))
@sync for (i, ((_, kind, nx, ny, br, periods), kh)) in enumerate(jobs)
    @async rs[i] = sound_run(kind, kh; nx, ny, v=0.8, branch=br, periods, etas=0.02, env=C4)
end
run_of(name, kh) = rs[findfirst(j -> j[1][1] == name && j[2] == kh, jobs)]

println("moving_convergence")
@printf("  %16s %6s %10s %10s\n", "wave", "kh", "Γ/Γ_ex", "ω/ω_ex")
for ((name,), kh) in jobs
    r = run_of(name, kh)
    ωr = abs(r.omega_exact) > 1e-8 ? r.omega / r.omega_exact : NaN
    @printf("  %16s %6.2f %10.5f %10.5f\n", name, kh, r.Gamma / r.Gamma_exact, ωr)
end
out = get(ENV, "SR_TESTOUT", "")
if !isempty(out)
    mkpath(out)
    runs = [Dict(string(k) => (v isa Symbol ? string(v) : v) for (k, v) in pairs(r)) for r in rs]
    open(io -> TOML.print(io, Dict("run" => runs)), joinpath(out, "moving_convergence.toml"), "w")
end

# the error of the damping, and of the frequency, of a wave at kh
errΓ(name, kh) = abs(run_of(name, kh).Gamma / run_of(name, kh).Gamma_exact - 1)
errω(name, kh) = abs(run_of(name, kh).omega / run_of(name, kh).omega_exact - 1)

for name in ("shear transverse", "sound with", "sound transverse")
    f = errΓ(name, 0.35) / errΓ(name, 0.5)
    check(f < 0.65, "$name: the error of Γ drops by $(round(f, digits=2)) (< 0.65)")
end
f = errω("sound against", 0.35) / errω("sound against", 0.5)
check(f < 0.9, "sound against: the error of ω drops by $(round(f, digits=2)) (< 0.9)")
e = errΓ("sound against", 0.35)
check(e < 1e-2, "sound against: Γ to 1% at kh = 0.35 ($(round(e, sigdigits=2)))")
g = [run_of("shear along", kh).Gamma / run_of("shear along", kh).Gamma_exact for kh in KHS]
check(abs(g[2] / g[1] - 1) < 5e-3, "shear along: Γ/Γ_exact the same at both kh to 0.5% " *
                                  "($(round.(g, digits=4)))")
finish("moving_convergence.jl")
