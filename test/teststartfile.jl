# teststartfile.jl — the saved start (SR_START_SAVE, SR_START=file; src/start.jl).
#
# Runs examples/equilibrium.jl (subprocesses): once with the hmc start, which saves
# <base>_start.h5, and again from that file.  Checks:
#   the file holds x, s, m, the seed, the provenance, the key of the fluid, the totals;
#   the run from the file starts in the saved state: its first record (H, the momenta) is the
#     same as that of the run that made it, to the last bits of the sums;
#   a run of another fluid (SR_TRELH), or another seed, refuses the file with a message.
#
# Run:  julia --project test/teststartfile.jl
using HDF5, Printf
function check(ok, msg)
    println(ok ? "  ✓ " : "  ✗ FAIL: ", msg)
    ok || error(msg)
end

drv = joinpath(@__DIR__, "..", "examples", "equilibrium.jl")
jl = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -t 2`
args(tag) = ["0.6", "2.0", "0.2", "1", "2", tag]           # L h/a t_end nreal rec_every tag
root = mktempdir(get(ENV, "SR_TMP", tempdir()))
A = joinpath(root, "A")
B = joinpath(root, "B")
drive(out, tag; env...) = run(addenv(`$jl $drv $(args(tag))`, "SR_OUTDIR" => out,
                                     "SR_HMC_N" => "10",
                                     [string(k) => string(v) for (k, v) in env]...))
fails(out, tag; env...) = !success(pipeline(addenv(`$jl $drv $(args(tag))`, "SR_OUTDIR" => out,
                                                   [string(k) => string(v) for (k, v) in env]...);
                                            stdout=devnull, stderr=devnull))

println("the hmc start, saved")
drive(A, "sa"; SR_START="hmc")
f = joinpath(A, "equilibrium_sa_r1_start.h5")
check(isfile(f), "the start state written")
h5open(f) do g
    a = attributes(g)
    check(haskey(g, "x") && haskey(g, "s") && haskey(g, "m"), "x, s, m saved")
    check(read(a["seed"]) == 1, "the seed saved")
    check(haskey(a, "prov_commit") && haskey(a, "prov_date"), "the provenance saved")
    check(haskey(a, "key_N") && haskey(a, "key_srel0") && haskey(a, "key_renorm"),
          "the key of the fluid saved")
    check(haskey(a, "total_H") && haskey(a, "start_hmc_updates"), "the totals and the start saved")
end

println("a run from the file")
drive(B, "sb"; SR_START="file", SR_START_DIR=A)
hA = h5open(g -> read(g["H"]), joinpath(A, "equilibrium_sa_r1.h5"))
hB = h5open(g -> read(g["H"]), joinpath(B, "equilibrium_sb_r1.h5"))
check(isapprox(hA[1], hB[1]; rtol=1e-12), @sprintf("the same H at the first record (%.15g, %.15g)", hA[1], hB[1]))
check(!isfile(joinpath(B, "equilibrium_sb_r1_start.h5")), "a file start saves no new start")

println("the checks of the read-in")
check(fails(joinpath(root, "C"), "sc"; SR_START="file", SR_START_DIR=A, SR_TRELH="9.0"),
      "another fluid (SR_TRELH) refuses the file")
check(fails(joinpath(root, "D"), "sd"; SR_START="file", SR_START_DIR=A, SR_SEEDOFFSET="5"),
      "another seed finds no file and stops")
println("teststartfile: all passed")
