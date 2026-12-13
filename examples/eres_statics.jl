# eres_statics.jl — stage E3 of docs/energy_residual.tex: the statics with and without the
# energy residual sweep, from the .h5 of equilibrium.jl (paired runs: the same seeds, so the
# same HMC starts).
#
# Run:  julia --project examples/eres_statics.jl <tag> <refdir> <dir1> [<dir2> …]
#   (SR_FIGDIR for the figure eres_statics_<tag>.png; ERES_SKIP, the fraction of records
#   skipped at the start, default 0.1)
#
# Per run, the time averages after the skip of:
#   KE       the momentum fluctuations over their equilibrium value;
#   sspr     rms s_a/s̄ − 1;  Vspr  rms V_a/V̄ − 1;
#   P        (T0^xx + T0^yy)/2 over the box area (the ideal constitutive form, kinetic included);
#   var T0xy the kinetic flux Σ m_x v_y, its variance over the area;
#   var W, var A, var F   the xy pair virial and its arrangement and pressure-fluctuation parts
#                          (T0 rows 4:6, SR_RECORD_VIR), their variances over the area;
#   dH       the largest |H/H0 − 1|.
# Then the mean over the runs of each set, its standard error, and the difference from the
# reference in units of the combined error.
using Printf, Statistics, HDF5, TOML
include(joinpath(@__DIR__, "plotsetup.jl"))

const SKIP = parse(Float64, get(ENV, "ERES_SKIP", "0.1"))
const QS = ["KE", "sspr", "Vspr", "P", "var T0xy", "var W", "var A", "var F", "dH"]

function run_stats(path)
    h5open(path, "r") do f
        t = read(f["t"])
        n = length(t)
        i0 = max(1, round(Int, SKIP * n)) + 1
        r = i0:n
        at = attributes(f)
        area = haskey(at, "L") ? prod(read(at["L"])) : NaN
        T0 = read(f["T0"])
        KE = read(f["KE"])
        H = read(f["H"])
        s = Dict{String,Float64}()
        s["KE"] = mean(KE[r])
        s["sspr"] = mean(read(f["sspr"])[r])
        s["Vspr"] = mean(read(f["Vspr"])[r])
        s["P"] = mean((T0[1, r] .+ T0[3, r]) ./ 2)
        s["var T0xy"] = var(T0[2, r])
        if size(T0, 1) >= 6
            s["var W"] = var(T0[4, r])
            s["var A"] = var(T0[5, r])
            s["var F"] = var(T0[6, r])
        else
            s["var W"] = s["var A"] = s["var F"] = NaN
        end
        s["dH"] = maximum(abs.(H))
        sa = TOML.parsefile(replace(path, r"\.h5$" => ".toml"))["numbers"]["derived"]["s_a"]
        tmic = read(at["h"]) * sqrt(sa)
        ser = (t=t[r] ./ tmic, KE=KE[r], P=(T0[1, r] .+ T0[3, r]) ./ 2, T0xy2=T0[2, r] .^ 2,
               F2=size(T0, 1) >= 6 ? T0[6, r] .^ 2 : fill(NaN, length(r)),
               eres=haskey(f, "eres") ? read(f["eres"]) : nothing)
        return s, ser
    end
end

function set_stats(dir)
    fs = sort(filter(endswith(".h5"), readdir(dir; join=true)))
    rs = [run_stats(f) for f in fs]
    return [r[1] for r in rs], [r[2] for r in rs], fs
end

tag = ARGS[1]
ref, refser, reff = set_stats(ARGS[2])
sets = [(basename(rstrip(d, '/')), set_stats(d)...) for d in ARGS[3:end]]

msd(v) = (mean(v), std(v) / sqrt(length(v)))
println("E3 statics ($tag): reference ", basename(rstrip(ARGS[2], '/')), " (", length(ref),
        " runs); each set: mean ± s.e. over runs, Δ = set − ref in units of the combined s.e.")
@printf("%-10s %22s", "", "reference")
for (name, _, _, fs) in sets
    @printf(" %30s", "$name ($(length(fs)))")
end
println()
for q in QS
    mr, er = msd([s[q] for s in ref])
    @printf("%-10s %13.6g ± %-7.2g", q, mr, er)
    for (name, st, _, _) in sets
        m, e = msd([s[q] for s in st])
        z = (m - mr) / sqrt(e^2 + er^2)
        @printf(" %13.6g ± %-7.2g Δ%+5.1f", m, e, z)
    end
    println()
end
for (name, _, ser, _) in sets
    er = ser[1].eres
    er === nothing && continue
    acc = mean(mean(s.eres[1, :]) for s in ser)
    fl = maximum(maximum(s.eres[5, :]) for s in ser)
    dE = maximum(maximum(s.eres[6, :]) for s in ser)
    lq = mean(mean(s.eres[3, :]) for s in ser)
    lr = mean(mean(s.eres[4, :]) for s in ser)
    @printf("%-22s energy sweep: acceptance %.3f, ln q mean %.3f rms %.3f, max flux %.1e, max |dΣE/ΣE| %.1e\n",
            name, acc, lq, lr, fl, dE)
end

# the raw curves: the run averages against time
fig, axs = subplots(1, 4; figsize=(16, 3.8))
cols = ["C0", "C3", "C2", "C1", "C4"]
for (k, (lab, ser)) in enumerate([("reference", refser); [(n, s) for (n, _, s, _) in sets]])
    t = ser[1].t
    nt = minimum(length(s.t) for s in ser)
    avg(f) = vec(mean(reduce(hcat, [f(s)[1:nt] for s in ser]); dims=2))
    c = k == 1 ? "k" : cols[k-1]
    axs[1].plot(t[1:nt], avg(s -> s.KE); color=c, lw=0.8, label=lab)
    axs[2].plot(t[1:nt], avg(s -> s.P); color=c, lw=0.8)
    axs[3].plot(t[1:nt], avg(s -> s.T0xy2); color=c, lw=0.8)
    axs[4].plot(t[1:nt], avg(s -> s.F2); color=c, lw=0.8)
end
axs[1].set_ylabel("KE / equilibrium")
axs[2].set_ylabel("(T0^xx + T0^yy)/2")
axs[3].set_ylabel("(Σ m_x v_y)²")
axs[4].set_ylabel("(Σ δP M^xy)²")
for a in axs
    a.set_xlabel("t / t_mic")
end
axs[1].legend(fontsize=9)
fig.suptitle("E3 statics, $tag: averages over the runs against time")
fig.tight_layout()
fig.savefig(figpath("eres_statics_$tag.png"); dpi=200)
println("wrote ", figpath("eres_statics_$tag.png"))
