# eres_e4.jl — stage E4 of docs/energy_residual.tex: does the energy residual shorten the slow
# part of the stress?  The every-step runs of E3 at set D (the virial split recorded,
# SR_RECORD_VIR) against the reference without the move (rsWv_ha3_n4_f9).
#
# Per run (as examples/resid_virial.jl):
#   J      = ΔG^xy/Δt (and G^yx), HG rows 10, 11; its stress-sweep part rows 14, 15
#   J_kin  = T0^xy, the mean of the two snapshots of a step;  J_vir = J − sweep − J_kin
#   the snapshot virial W^xy (T0 row 4) split into the arrangement at the mean pressure (row 5)
#   and the pressure fluctuations (row 6).
# Correlators C(τ) = <X(τ) X(0)>/(A T_rel w), xy and yx averaged; mean ± s.e. over runs.
# Units of docs/helfand2.tex: τ in t_mic, ν in ν_mic, C in ν_mic/t_mic (area = ν/ν_mic).
#
# Run: SR_FIGDIR=<dir> julia --project=. examples/eres_e4.jl <refdir> <dir1> [<dir2> …]
#   (E4_TAU: the largest lag in t_mic, default 3; E4_TAREA: the time of the areas, default 2)
using Printf, Statistics, HDF5, TOML
include(joinpath(@__DIR__, "plotsetup.jl"))

const TMAX = parse(Float64, get(ENV, "E4_TAU", "3"))
const TAREA = parse(Float64, get(ENV, "E4_TAREA", "2"))

function xcorr(x, y, nl)
    n = length(x)
    c = zeros(nl + 1)
    @inbounds for l in 0:nl
        s = 0.0
        for i in 1:(n - l)
            s += x[i+l] * y[i]
        end
        c[l+1] = s / (n - l)
    end
    return c
end

function onerun(f)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        L = a("L")
        A = L[1] * L[2]
        nrm = A * a("Trel") * a("w")
        h = a("h")
        t = read(g["t"])
        drec = t[2] - t[1]
        HG = read(g["HG"])
        T0 = read(g["T0"])
        k0 = size(HG, 2) ÷ 10
        HG = HG[:, k0:end]
        T0 = T0[:, k0:end]
        # s_a of the run: t_mic = h √s_a from ν0/ν_mic, with ν_mic = h/√s_a
        sa = TOML.parsefile(replace(f, r"\.h5$" => ".toml"))["numbers"]["derived"]["s_a"]
        tmic = h * sqrt(sa)
        numic = h / sqrt(sa)
        nl = min(round(Int, TMAX * tmic / drec), size(HG, 2) ÷ 2)
        J(r) = diff(HG[r, :]) ./ drec
        Jk = (T0[2, 1:end-1] .+ T0[2, 2:end]) ./ 2
        kk = zeros(nl + 1)
        vv = zeros(nl + 1)
        tot = zeros(nl + 1)
        for (rt, rs) in ((10, 14), (11, 15))
            Jt = J(rt)
            Jv = Jt .- J(rs) .- Jk
            kk .+= xcorr(Jk, Jk, nl)
            vv .+= xcorr(Jv, Jv, nl)
            tot .+= xcorr(Jt, Jt, nl)
        end
        Wa = T0[5, :]
        Wf = T0[6, :]
        W = T0[4, :]
        cu = numic / tmic                 # correlator unit
        return (; kk=kk ./ 2 ./ nrm ./ cu, vv=vv ./ 2 ./ nrm ./ cu, tot=tot ./ 2 ./ nrm ./ cu,
                aa=xcorr(Wa, Wa, nl) ./ nrm ./ cu, ff=xcorr(Wf, Wf, nl) ./ nrm ./ cu,
                af=(xcorr(Wa, Wf, nl) .+ xcorr(Wf, Wa, nl)) ./ nrm ./ cu,
                ww=xcorr(W, W, nl) ./ nrm ./ cu,
                x=collect(0:nl) .* (drec / tmic), d=drec / tmic, ν0=a("etas") / a("Trel") / numic)
    end
end

rsum(c, d) = d .* (cumsum(c) .- c[1] / 2)      # trapezoid running integral from τ = 0
const KEYS = (:kk, :vv, :tot, :aa, :ff, :af, :ww)

function loadset(dir)
    fs = sort(filter(endswith(".h5"), readdir(dir; join=true)))
    rs = [onerun(f) for f in fs]
    n = minimum(length(r.kk) for r in rs)
    d = rs[1].d
    out = Dict{Symbol,Any}()
    for k in KEYS
        M = reduce(hcat, [getfield(r, k)[1:n] for r in rs])
        S = reduce(hcat, [rsum(getfield(r, k)[1:n], d) for r in rs])
        out[k] = (vec(mean(M; dims=2)), vec(std(M; dims=2)) ./ sqrt(size(M, 2)))
        out[Symbol(k, :_sum)] = (vec(mean(S; dims=2)), vec(std(S; dims=2)) ./ sqrt(size(S, 2)))
    end
    return (; name=basename(rstrip(dir, '/')), x=rs[1].x[1:n], d, ν0=rs[1].ν0, nrun=length(rs), out)
end

sets = [loadset(d) for d in ARGS]
ia(s) = min(round(Int, TAREA / s.d) + 1, length(s.x))

println("E4 at set D: areas at τ = $(TAREA) t_mic, in ν_mic (ν0 = $(round(sets[1].ν0, sigdigits=3)) ν_mic); Δ against the first set in combined s.e.")
@printf("%-22s %4s %16s %16s %16s %16s %16s %16s\n", "set", "runs", "total (GK)", "kinetic", "virial (flux)",
        "arrangement", "pressure fl.", "cross a×f")
for s in sets
    @printf("%-22s %4d", s.name, s.nrun)
    for k in (:tot, :kk, :vv, :aa, :ff, :af)
        m, e = s.out[Symbol(k, :_sum)]
        i = ia(s)
        @printf(" %8.4f ± %-5.4f", m[i], e[i])
    end
    println()
end
println("\nequal-time values C(0) (ν_mic/t_mic) and the 1/e time of the pressure-fluctuation correlator (t_mic):")
for s in sets
    f = s.out[:ff][1]
    ie = findfirst(<(f[1] / ℯ), f)
    @printf("%-22s  C_ff(0) %.4f  C_aa(0) %.4f  C_kk(0) %.4f   t_1/e(ff) %s\n", s.name, f[1],
            s.out[:aa][1][1], s.out[:kk][1][1], ie === nothing ? "—" : @sprintf("%.3f", s.x[ie]))
end

# the figure: the raw correlators and their running sums
fig, axs = subplots(2, 3; figsize=(14, 7.5))
cols = ["k", "C0", "C3", "C2", "C1", "C4", "C5"]
for (j, s) in enumerate(sets)
    c = cols[mod1(j, length(cols))]
    for (p, k, ttl) in ((1, :ff, "pressure fluctuations  Σ(P_a − P̄)M_a^xy"),
                        (2, :aa, "arrangement  P̄ Σ M_a^xy"),
                        (3, :tot, "total stress flux (Green–Kubo)"))
        m, e = s.out[k]
        ax = axs[1, p]
        ax.plot(s.x, m; color=c, lw=0.9, label=s.name)
        ax.fill_between(s.x, m .- e, m .+ e; color=c, alpha=0.2, lw=0)
        ax.set_title(ttl; fontsize=10)
        ms, es = s.out[Symbol(k, :_sum)]
        ax = axs[2, p]
        ax.plot(s.x, ms; color=c, lw=0.9)
        ax.fill_between(s.x, ms .- es, ms .+ es; color=c, alpha=0.2, lw=0)
    end
end
for p in 1:3
    axs[1, p].set_ylabel("C(τ)  [ν_mic / t_mic]")
    axs[2, p].set_ylabel("running sum  [ν_mic]")
    axs[2, p].set_xlabel("τ / t_mic")
    axs[1, p].set_xlabel("τ / t_mic")
    axs[1, p].axhline(0; color="0.6", lw=0.5)
end
axs[1, 3].set_ylim(-0.1, 0.6)
axs[2, 3].axhline(sets[1].ν0; color="0.4", ls="--", lw=0.8)
axs[2, 3].text(0.02, sets[1].ν0, " ν0"; va="bottom", fontsize=9)
axs[1, 1].legend(fontsize=9; loc="upper right")
fig.suptitle("E4, set D (ℓ/h = 0.015, λ = 7.1, nh² = 10.4, (N,f) = (4,9)): stress correlators with and without the energy move")
fig.tight_layout()
fig.savefig(figpath("eres_e4_setD.png"); dpi=200)
println("wrote ", figpath("eres_e4_setD.png"))
