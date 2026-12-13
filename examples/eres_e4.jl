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
# Run: SR_FIGDIR=<dir> julia --project=. examples/eres_e4.jl <set> [<set> …]
#   a set is a directory, or name=dir1,dir2 to pool runs (the first set is the reference);
#   E4_TAU: the largest lag in t_mic (default 3); E4_TAREA: the lag of the areas (default 2);
#   E4_V2DIR: the (1,1) runs at the same h/a whose first MSD points give the static v_th² (for
#   t_mem = D/v_th²); E4_TAG: the figure names eres_e4_<tag>[_<set>].png (default setD).
#
# The table in units of ν0 and t_mic: t_mem; the areas of the kinetic part (J_kin), the arrangement
# and pressure-fluctuation parts of the snapshot virial, the cross terms kinetic × virial (flux)
# and arrangement × pressure; their sum; the total Green–Kubo area; the acceptances.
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
        kv = zeros(nl + 1)
        for (rt, rs) in ((10, 14), (11, 15))
            Jv = J(rt) .- J(rs) .- Jk
            kv .+= xcorr(Jk, Jv, nl) .+ xcorr(Jv, Jk, nl)
        end
        tp = read(g["part_t"])
        msd = read(g["part_MSD"])
        i1 = findfirst(>=(1.0), tp)
        i2 = findfirst(>=(5.0), tp)
        D = (msd[i2] - msd[i1]) / (4 * (tp[i2] - tp[i1]))
        v2f = (tp[2] * msd[1] / (2tp[1]^2) - tp[1] * msd[2] / (2tp[2]^2)) / (tp[2] - tp[1])
        acc = (s=mean(read(g["acc_s"])), r=mean(read(g["acc_r"])),
               e=haskey(g, "eres") ? mean(read(g["eres"])[1, :]) : NaN)
        Wa = T0[5, :]
        Wf = T0[6, :]
        W = T0[4, :]
        cu = numic / tmic                 # correlator unit
        return (; kv=kv ./ 2 ./ nrm ./ cu, D, v2f, acc, tmic, numic, kk=kk ./ 2 ./ nrm ./ cu, vv=vv ./ 2 ./ nrm ./ cu, tot=tot ./ 2 ./ nrm ./ cu,
                aa=xcorr(Wa, Wa, nl) ./ nrm ./ cu, ff=xcorr(Wf, Wf, nl) ./ nrm ./ cu,
                af=(xcorr(Wa, Wf, nl) .+ xcorr(Wf, Wa, nl)) ./ nrm ./ cu,
                ww=xcorr(W, W, nl) ./ nrm ./ cu,
                x=collect(0:nl) .* (drec / tmic), d=drec / tmic, ν0=a("etas") / a("Trel") / numic)
    end
end

rsum(c, d) = d .* (cumsum(c) .- c[1] / 2)      # trapezoid running integral from τ = 0
const KEYS = (:kk, :vv, :tot, :aa, :ff, :af, :ww, :kv)

function loadset(arg)
    name, dirs = occursin('=', arg) ? (split(arg, '=')[1], split(split(arg, '=')[2], ',')) :
                 (basename(rstrip(arg, '/')), [arg])
    fs = sort(vcat([filter(endswith(".h5"), readdir(d; join=true)) for d in dirs]...))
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
    return (; name=String(name), x=rs[1].x[1:n], d, ν0=rs[1].ν0, nrun=length(rs), out, rs)
end

sets = [loadset(d) for d in ARGS]
ia(s) = min(round(Int, TAREA / s.d) + 1, length(s.x))

const TAG = get(ENV, "E4_TAG", "setD")
# the static v_th² (code units) from the (1,1) runs at the same h/a, if given
function v2first(f)
    h5open(f) do g
        tp = read(g["part_t"])
        msd = read(g["part_MSD"])
        (tp[2] * msd[1] / (2tp[1]^2) - tp[1] * msd[2] / (2tp[2]^2)) / (tp[2] - tp[1])
    end
end
V2 = haskey(ENV, "E4_V2DIR") ? mean(v2first(f) for f in
         sort(filter(endswith(".h5"), readdir(ENV["E4_V2DIR"]; join=true)))) : NaN
mse(v) = (mean(v), std(v) / sqrt(length(v)))
area(s, k) = (m = s.out[Symbol(k, :_sum)]; i = ia(s); (m[1][i], m[2][i]))
ν0u(s) = s.ν0                                  # ν0 in ν_mic: areas / ν0u are in ν0

println("E4 ($TAG): areas at τ = $(TAREA) t_mic, in units of ν0 (ν0 = $(round(sets[1].ν0, sigdigits=3)) ν_mic); t_mem in t_mic")
@printf("%-18s %4s %7s %13s %13s %13s %13s %13s %13s %13s %6s %6s %6s\n", "set", "runs", "t_mem",
        "kinetic", "arrangement", "pressure fl.", "kin×vir", "arr×pres", "sum", "total GK",
        "acc_s", "acc_r", "acc_E")
for s in sets
    Ds = [r.D for r in s.rs]
    tm = mean(Ds) / V2 / s.rs[1].tmic
    @printf("%-18s %4d %7.4f", s.name, s.nrun, tm)
    # the sum per run, for its error
    i = ia(s)
    sums = Float64[]
    for r in s.rs
        n = length(s.x)
        push!(sums, sum(rsum(getfield(r, k)[1:n], s.d)[i] for k in (:kk, :aa, :ff, :kv, :af)))
    end
    for k in (:kk, :aa, :ff, :kv, :af)
        m, e = area(s, k)
        @printf(" %6.3f±%-5.3f", m / ν0u(s), e / ν0u(s))
    end
    m, e = mse(sums)
    @printf(" %6.3f±%-5.3f", m / ν0u(s), e / ν0u(s))
    m, e = area(s, :tot)
    @printf(" %6.3f±%-5.3f", m / ν0u(s), e / ν0u(s))
    @printf(" %6.3f %6.3f %6.3f\n", mean(r.acc.s for r in s.rs), mean(r.acc.r for r in s.rs),
            mean(r.acc.e for r in s.rs))
end
println("(sum = kinetic + arrangement + pressure fl. + kin×vir + arr×pres; v_th² = $(round(V2, sigdigits=4)) from E4_V2DIR)")
println("\nequal-time values C(0) (ν_mic/t_mic) and the 1/e time of the pressure-fluctuation correlator (t_mic):")
for s in sets
    f = s.out[:ff][1]
    ie = findfirst(<(f[1] / ℯ), f)
    @printf("%-22s  C_ff(0) %.4f  C_aa(0) %.4f  C_kk(0) %.4f   t_1/e(ff) %s\n", s.name, f[1],
            s.out[:aa][1][1], s.out[:kk][1][1], ie === nothing ? "—" : @sprintf("%.3f", s.x[ie]))
end

# one figure per set: the correlators the areas were read from, and their running sums, in ν0
for s in sets
    fig, axs = subplots(2, 3; figsize=(14, 7.2))
    u = ν0u(s)
    for (p, ks, ttl) in ((1, ((:kk, "kinetic", "C0"), (:kv, "kinetic × virial", "C1")), "kinetic"),
                         (2, ((:aa, "arrangement", "C2"), (:ff, "pressure fl.", "C3"), (:af, "arr × pres", "C4")),
                          "snapshot virial"),
                         (3, ((:tot, "total (Green–Kubo)", "k"),), "total stress flux"))
        for (k, lab, c) in ks
            m, e = s.out[k]
            axs[1, p].plot(s.x, m ./ u; color=c, lw=0.9, label=lab)
            axs[1, p].fill_between(s.x, (m .- e) ./ u, (m .+ e) ./ u; color=c, alpha=0.2, lw=0)
            ms, es = s.out[Symbol(k, :_sum)]
            axs[2, p].plot(s.x, ms ./ u; color=c, lw=0.9, label=lab)
            axs[2, p].fill_between(s.x, (ms .- es) ./ u, (ms .+ es) ./ u; color=c, alpha=0.2, lw=0)
        end
        axs[1, p].set_title(ttl; fontsize=10)
        axs[1, p].axhline(0; color="0.6", lw=0.5)
        axs[1, p].set_ylabel("C(τ) t_mic / ν0")
        axs[2, p].set_ylabel("running sum / ν0")
        axs[2, p].set_xlabel("τ / t_mic")
        axs[1, p].set_xlabel("τ / t_mic")
        axs[2, p].axvline(TAREA; color="0.5", ls=":", lw=0.8)
        axs[1, p].legend(fontsize=9)
    end
    axs[1, 3].set_ylim(-1, 5)
    axs[2, 3].axhline(1; color="0.4", ls="--", lw=0.8)
    fig.suptitle("E4 ($TAG), $(s.name): $(s.nrun) runs; areas read at τ = $(TAREA) t_mic (dotted)")
    fig.tight_layout()
    fig.savefig(figpath("eres_e4_$(TAG)_$(s.name).png"); dpi=200)
    close(fig)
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
fig.suptitle("E4 ($TAG): stress correlators with and without the energy move")
fig.tight_layout()
fig.savefig(figpath("eres_e4_$TAG.png"); dpi=200)
println("wrote ", figpath("eres_e4_$TAG.png"))
