# gaussian.jl — the Gaussian blob of examples/gaussian.jl against its reference: e and M_x
# along x at y = Ly/2 at t_end must be those of test/reference/gaussian.toml (2026-11-28;
# renewed 2026-11-29 for the units, s = T², its header).
#
# The run: examples/gaussian.jl 1.0 2.0 1.0 (L = 1, h/a = 2, t_end = 1, about 1800
# particles, 71 steps; the defaults otherwise), as a subprocess, figures off.
#
# The reference is the code of its day, not an exact solution: the test catches any change
# of the deterministic numerics (the ideal step, the viscous step, the EOS, the set-up)
# beyond roundoff.  The deterministic step does not depend on the number of threads.
#
# Tolerance: 1e-8 of the amplitude A = 1 (roundoff between machines is far smaller over 71
# steps).  After a deliberate change of the numerics, renew the reference (its header
# says how).
include(joinpath(@__DIR__, "lib", "waves.jl"))     # JULIA, check, finish

const GAUSS = joinpath(@__DIR__, "..", "..", "examples", "gaussian.jl")
const REF = joinpath(@__DIR__, "..", "reference", "gaussian.toml")

dir = mktempdir()
log = joinpath(dir, "run.log")
# Wendland C2, the kernel of the reference (the default is C4 since 2026-12-07)
cmd = addenv(`$JULIA $GAUSS 1.0 2.0 1.0 run`, "SR_PLOT" => "0", "SR_OUTDIR" => dir,
             "SPH_KERNEL" => "wc2")
if !success(pipeline(cmd; stdout=log, stderr=log))
    println(read(log, String))
    error("examples/gaussian.jl failed; its output is above")
end

new = TOML.parsefile(joinpath(dir, "run_slice.toml"))
ref = TOML.parsefile(REF)
println("gaussian: N = $(new["N"]), $(new["steps"]) steps")

check(new["args"] == ref["args"] && new["physics"] == ref["physics"],
      "the inputs are those of the reference")
check(new["N"] == ref["N"] && new["steps"] == ref["steps"],
      "the same particles and steps as the reference ($(ref["N"]), $(ref["steps"]))")
check(new["x"] == ref["x"], "the same slice positions")

A = ref["physics"]["A"]
for (key, name) in (("e_start", "e at the start"), ("e", "e at t_end"), ("Mx", "M_x at t_end"))
    diff = maximum(abs.(Float64.(new[key]) .- Float64.(ref[key]))) / A
    check(diff < 1e-8, "$name within 1e-8 of the reference ($(round(diff, sigdigits=2)))")
end
finish("gaussian.jl")
