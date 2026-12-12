# resid_virial.jl — the virial test (docs/residual_plan.tex, sec:virial): the stress flux of the
# every-step runs rsW (and rsWv, with SR_RECORD_VIR) split into kinetic and virial, at h/a = 2, 3, 4.
#
#   J      = ΔG^xy/Δt (and G^yx), HG rows 10, 11;  sweep part rows 14, 15
#   J_kin  = T0^xy (m_x v_y summed), the mean of the two snapshots of a step
#   J_vir  = J − sweep − J_kin
# Correlators C(τ) = <J(τ) J(0)>/(A T_rel w), averaged over xy and yx, per run, then mean ± s.e. over
# runs.  Units common to the three h/a: viscosities in ℓ_S c_s, times in h/c_s, so C is in
# ℓ_S c_s²/h and the area under C against τ/(h/c_s) is ν/(ℓ_S c_s).
# With SR_RECORD_VIR (T0 rows 4:7): the snapshot virial W^xy split into the arrangement at the
# mean pressure (row 5) and the pressure fluctuations (row 6), with their correlators.
#
# Run: SR_FIGDIR=<dir> julia --project=. examples/resid_virial.jl
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using Printf, Statistics, HDF5, TOML

const S = joinpath(ENV["SCRATCH"], "sph", "resid")
const HA = (2, 3, 4)
const NLAG = parse(Float64, get(ENV, "RV_TAU", "40"))   # lags to this many h/c_s
const TAREA = 20.0                                      # areas and ν_bare at 20 h/c_s
files(dir) = isdir(dir) ? sort(filter(f -> endswith(f, ".h5"), readdir(dir; join=true))) : String[]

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
    c
end

function onerun(f)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        L = a("L"); A = L[1] * L[2]
        nrm = A * a("Trel") * a("w")
        h = a("h"); cs = sqrt(a("cs2"))
        t = read(g["t"]); drec = t[2] - t[1]
        HG = read(g["HG"]); T0 = read(g["T0"])
        k0 = size(HG, 2) ÷ 10
        HG = HG[:, k0:end]; T0 = T0[:, k0:end]
        tu = h / cs
        nl = min(round(Int, NLAG * tu / drec), size(HG, 2) ÷ 2)
        J(r) = diff(HG[r, :]) ./ drec
        Jk = (T0[2, 1:end-1] .+ T0[2, 2:end]) ./ 2
        kk = zeros(nl + 1); vv = zeros(nl + 1); kv = zeros(nl + 1); tot = zeros(nl + 1)
        for (rt, rs) in ((10, 14), (11, 15))
            Jt = J(rt)
            Jv = Jt .- J(rs) .- Jk
            kk .+= xcorr(Jk, Jk, nl)
            vv .+= xcorr(Jv, Jv, nl)
            kv .+= xcorr(Jk, Jv, nl) .+ xcorr(Jv, Jk, nl)
            tot .+= xcorr(Jt, Jt, nl)
        end
        sp = nothing
        if size(T0, 1) >= 7
            Wa = T0[5, :]; Wf = T0[6, :]; W = T0[4, :]
            sp = (; aa=xcorr(Wa, Wa, nl) ./ nrm, ff=xcorr(Wf, Wf, nl) ./ nrm,
                  af=(xcorr(Wa, Wf, nl) .+ xcorr(Wf, Wa, nl)) ./ nrm, ww=xcorr(W, W, nl) ./ nrm)
        end
        toml = TOML.parsefile(replace(f, r"\.h5$" => ".toml"))
        der = toml["numbers"]["derived"]; fl = toml["numbers"]["fluid"]
        (; kk=kk ./ 2 ./ nrm, vv=vv ./ 2 ./ nrm, kv=kv ./ 2 ./ nrm, tot=tot ./ 2 ./ nrm, sp,
           τ=collect(0:nl) .* drec, drec, h, cs, tu, sa=der["s_a"], ν0=a("etas") / a("Trel"),
           ellS=fl["ell"] / der["ell_over_ellS"], N=a("N"), A,
           tp=read(g["part_t"]), msd=read(g["part_MSD"]))
    end
end

mse(v) = (M = reduce(hcat, v); (vec(mean(M; dims=2)), vec(std(M; dims=2)) ./ sqrt(size(M, 2))))
rsum(c, d) = d .* (cumsum(c) .- c[1] / 2)          # trapezoid running integral from τ = 0

# v_th² from the first two MSD points (ballistic at (1,1)), D from the slope between t = 1 and 5
function v2_first(r)
    t1, t2 = r.tp[1], r.tp[2]
    a1, a2 = r.msd[1] / (2t1^2), r.msd[2] / (2t2^2)
    (t2 * a1 - t1 * a2) / (t2 - t1)
end
function Dslope(r)
    i1 = findfirst(>=(1.0), r.tp); i2 = findfirst(>=(5.0), r.tp)
    (r.msd[i2] - r.msd[i1]) / (4 * (r.tp[i2] - r.tp[i1]))
end

sets = Dict{String,Any}()
for ha in HA, nf in ("n4_f9", "n1_f1", "n1_f9"), pre in ("rsW", "rsWv")
    fs = files(joinpath(S, "$(pre)_ha$(ha)_$(nf)"))
    isempty(fs) && continue
    rs = [onerun(f) for f in fs]
    nmin = minimum(length(r.kk) for r in rs)
    cut(x) = x[1:nmin]
    sets["$(pre)_ha$(ha)_$(nf)"] = (; rs, ha, nf, pre, nmin, τ=rs[1].τ[1:nmin],
        kk=mse([cut(r.kk) for r in rs]), vv=mse([cut(r.vv) for r in rs]), kv=mse([cut(r.kv) for r in rs]),
        tot=mse([cut(r.tot) for r in rs]),
        sp=rs[1].sp === nothing ? nothing :
           (; aa=mse([cut(r.sp.aa) for r in rs]), ff=mse([cut(r.sp.ff) for r in rs]),
              af=mse([cut(r.sp.af) for r in rs]), ww=mse([cut(r.sp.ww) for r in rs])))
end

# the static v_th² per h/a from the (1,1) runs; D per set; t_mem = D/v_th²
V2 = Dict(ha => mean(v2_first(r) for r in sets["rsW_ha$(ha)_n1_f1"].rs) for ha in HA if haskey(sets, "rsW_ha$(ha)_n1_f1"))

function numbers(name)
    s = sets[name]; r1 = s.rs[1]
    U = r1.ellS * r1.cs                 # viscosity unit ℓ_S c_s
    CU = U / r1.tu                      # correlator unit ℓ_S c_s²/h
    d = r1.drec
    ia = min(round(Int, TAREA * r1.tu / d) + 1, s.nmin)
    Ds = [Dslope(r) for r in s.rs]; D = mean(Ds); dD = std(Ds) / sqrt(length(Ds))
    v2 = V2[s.ha]; tmem = D / v2
    vm = s.vv[1]
    # the slow part: from the largest value at lags ≥ 1 step (the zero lag holds a white
    # part of one step), down to 1/e of it and to the first zero
    ip = argmax(vm[2:end]) + 1
    i_e = findfirst(<(vm[ip] / ℯ), vm[ip:end])
    i_e = i_e === nothing ? nothing : i_e + ip - 1
    i_0 = findfirst(<=(0), vm[ip:end])
    i_0 = i_0 === nothing ? nothing : i_0 + ip - 1
    per(f) = (x = [rsum(f(r)[1:s.nmin], d)[ia] for r in s.rs]; (mean(x), std(x) / sqrt(length(x))))
    akk = per(r -> r.kk); avv = per(r -> r.vv); akv = per(r -> r.kv)
    nub = per(r -> r.tot)
    (; U, CU, tmem, tmic=r1.h * sqrt(r1.sa), D, dD, v2, sa=r1.sa, nh2=r1.N / r1.A * r1.h^2,
       ν0=r1.ν0, numic=r1.h / sqrt(r1.sa), cs=r1.cs, h=r1.h, tu=r1.tu, ellS=r1.ellS, d,
       kk0=s.kk[1][1], vv0=vm[1], te=i_e === nothing ? NaN : s.τ[i_e], t0=i_0 === nothing ? NaN : s.τ[i_0],
       akk, avv, akv, nub)
end

NUM = Dict(name => numbers(name) for name in keys(sets))

println("virial test: units ℓ_S c_s (viscosity), h/c_s (time); areas and ν_bare at $(TAREA) h/c_s")
@printf("%-20s %5s %6s %6s %6s %6s %7s %7s %8s %8s %8s %8s %8s %8s %8s %8s\n", "set", "runs", "nh2", "s_a",
        "ν0/νmic", "cs/vth", "tmem", "tmic", "var kin", "var vir", "t_1/e", "t_0", "A_kk", "A_vv", "A_kv",
        "νb−ν0")
for name in sort(collect(keys(sets)))
    n = NUM[name]
    @printf("%-20s %5d %6.2f %6.1f %6.3f %6.2f %7.3f %7.2f %8.4f %8.4f %8.2f %8.2f %5.3f(%2.0f) %5.3f(%2.0f) %6.3f(%2.0f) %5.3f(%2.0f)  D=%.3g(%.0f) [D/ℓ_S c_s]\n",
            name, length(sets[name].rs), n.nh2, n.sa, n.ν0 / n.numic, n.cs / sqrt(n.v2), n.tmem / n.tu, n.tmic / n.tu,
            n.kk0 / n.CU, n.vv0 / n.CU, n.te / n.tu, n.t0 / n.tu,
            n.akk[1] / n.U, 1000n.akk[2] / n.U, n.avv[1] / n.U, 1000n.avv[2] / n.U, n.akv[1] / n.U, 1000n.akv[2] / n.U,
            (n.nub[1] - n.ν0) / n.U, 1000n.nub[2] / n.U, n.D / n.U, 1000n.dD / n.U)
end
for name in sort(collect(keys(sets)))
    s = sets[name]; s.sp === nothing && continue
    n = NUM[name]; d = n.d
    ia = min(round(Int, TAREA * n.tu / d) + 1, s.nmin)
    ar(c) = rsum(c, d)[ia] / n.U
    @printf("split %-16s  zero lag (ℓ_S c_s²/h): W %.4f  arr %.4f  fl %.4f  cross %.4f;  areas (ℓ_S c_s): W %.4f arr %.4f fl %.4f cross %.4f\n",
            name, s.sp.ww[1][1] / n.CU, s.sp.aa[1][1] / n.CU, s.sp.ff[1][1] / n.CU, s.sp.af[1][1] / n.CU,
            ar(s.sp.ww[1]), ar(s.sp.aa[1]), ar(s.sp.ff[1]), ar(s.sp.af[1]))
end

# ── figure ──────────────────────────────────────────────────────────────────────
include(joinpath(@__DIR__, "plotsetup.jl"))
const COL = Dict(2 => "C0", 3 => "C1", 4 => "C2")
const PCOL = Dict("kk" => "C0", "vv" => "C3", "kv" => "C7")
const PLAB = Dict("kk" => "kinetic × kinetic", "vv" => "virial × virial", "kv" => "cross")

function band!(ax, x, m, e; c, lw=1.4, ls="-", label=nothing)
    ax.plot(x, m; color=c, lw, ls, label)
    ax.fill_between(x, m .- e, m .+ e; color=c, alpha=0.25, lw=0)
end
function marks!(ax, n; c="k")
    for (tt, ls) in ((n.tmem, "--"), (n.tmic, ":"))
        ax.axvline(tt / n.tu; color=c, ls, lw=0.9, alpha=0.7)
    end
end

base(ha) = "rsW_ha$(ha)_n4_f9"
fig, axs = subplots(3, 3; figsize=(15, 12.6))
# (a) one panel per h/a, same vertical scale
for (j, ha) in enumerate(HA)
    ax = axs[1, j]; nm = base(ha); haskey(sets, nm) || continue
    s = sets[nm]; n = NUM[nm]
    x = s.τ[2:end] ./ n.tu
    for p in ("kk", "vv", "kv")
        m, e = getfield(s, Symbol(p))
        band!(ax, x, m[2:end] ./ n.CU, e[2:end] ./ n.CU; c=PCOL[p],
              label=@sprintf("%s (τ=0: %.3f)", PLAB[p], m[1] / n.CU))
    end
    marks!(ax, n)
    ax.axhline(0; color="k", lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(n.d / n.tu, NLAG)
    ax.set_title(@sprintf("(a) h/a = %d, nh² = %.1f, (N,f) = (4,9)", ha, n.nh2))
    ax.set_xlabel("τ / (h/c_s)"); ax.set_ylabel("C(τ)  [ℓ_S c_s²/h]")
    ax.legend(fontsize=9, loc="upper right")
end
ylo = minimum(ax.get_ylim()[1] for ax in axs[1, :]); yhi = maximum(ax.get_ylim()[2] for ax in axs[1, :])
for ax in axs[1, :]; ax.set_ylim(ylo, yhi); end
# (b) overlays: virial × virial, cross, kinetic × kinetic, for the three h/a
for (j, p) in enumerate(("vv", "kv", "kk"))
    ax = axs[2, j]
    for ha in HA
        nm = base(ha); haskey(sets, nm) || continue
        s = sets[nm]; n = NUM[nm]; m, e = getfield(s, Symbol(p))
        band!(ax, s.τ[2:end] ./ n.tu, m[2:end] ./ n.CU, e[2:end] ./ n.CU; c=COL[ha],
              label=@sprintf("h/a = %d (τ=0: %.3f)", ha, m[1] / n.CU))
        marks!(ax, n; c=COL[ha])
    end
    ax.axhline(0; color="k", lw=0.6)
    ax.set_xscale("log"); ax.set_xlim(NUM[base(3)].d / NUM[base(3)].tu / 2, NLAG)
    ax.set_title("(b) $(PLAB[p]), (4,9)"); ax.set_xlabel("τ / (h/c_s)"); ax.set_ylabel("C(τ)  [ℓ_S c_s²/h]")
    ax.legend(fontsize=9, loc="upper right")
end
# (c) running sums of each part, per h/a
for (j, ha) in enumerate(HA)
    ax = axs[3, j]; nm = base(ha); haskey(sets, nm) || continue
    s = sets[nm]; n = NUM[nm]; d = n.d
    x = s.τ ./ n.tu
    for p in ("kk", "vv", "kv")
        M = reduce(hcat, [rsum(getfield(r, Symbol(p))[1:s.nmin], d) for r in s.rs]) ./ n.U
        m = vec(mean(M; dims=2)); e = vec(std(M; dims=2)) ./ sqrt(size(M, 2))
        band!(ax, x[2:end], m[2:end], e[2:end]; c=PCOL[p], label=PLAB[p])
    end
    M = reduce(hcat, [rsum(r.tot[1:s.nmin], d) for r in s.rs]) ./ n.U
    ax.plot(x[2:end], vec(mean(M; dims=2))[2:end]; color="k", lw=1.2, label="total (Green–Kubo)")
    ax.axhline(n.ν0 / n.U; color="k", ls="-.", lw=0.9, label="ν₀")
    marks!(ax, n)
    ax.set_xscale("log"); ax.set_xlim(n.d / n.tu, NLAG)
    ax.set_title(@sprintf("(c) running sums, h/a = %d", ha))
    ax.set_xlabel("τ / (h/c_s)"); ax.set_ylabel("∫₀^τ C  [ℓ_S c_s]")
    ax.legend(fontsize=9, loc="upper left")
end
fig.tight_layout()
out = figpath("resid_virial.png")
savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)

# the split figure, if any rsWv set is there
vs = [ha for ha in HA if haskey(sets, "rsWv_ha$(ha)_n4_f9")]
if !isempty(vs)
    fig, axs = subplots(1, length(vs) + 1; figsize=(5 * (length(vs) + 1), 4.3))
    for (j, ha) in enumerate(vs)
        nm = "rsWv_ha$(ha)_n4_f9"; s = sets[nm]; n = NUM[nm]; ax = axs[j]
        x = s.τ[2:end] ./ n.tu
        for (k, c, lab) in ((:ww, "k", "W × W (total)"), (:aa, "C0", "arrangement × arrangement"),
                            (:ff, "C3", "pressure fl. × pressure fl."), (:af, "C7", "cross"))
            m, e = getfield(s.sp, k)
            band!(ax, x, m[2:end] ./ n.CU, e[2:end] ./ n.CU; c, label=@sprintf("%s (τ=0: %.3f)", lab, m[1] / n.CU))
        end
        marks!(ax, n); ax.axhline(0; color="k", lw=0.6)
        ax.set_xscale("log"); ax.set_xlim(n.d / n.tu, NLAG)
        ax.set_title(@sprintf("snapshot virial split, h/a = %d, (4,9)", ha))
        ax.set_xlabel("τ / (h/c_s)"); ax.set_ylabel("C(τ)  [ℓ_S c_s²/h]"); ax.legend(fontsize=8.5, loc="upper right")
    end
    ax = axs[end]
    for ha in vs
        nm = "rsWv_ha$(ha)_n4_f9"; s = sets[nm]; n = NUM[nm]; d = n.d
        for (k, ls) in ((:aa, "-"), (:ff, "--"), (:af, ":"))
            ax.plot(s.τ[2:end] ./ n.tu, rsum(getfield(s.sp, k)[1], d)[2:end] ./ n.U; color=COL[ha], ls,
                    label="h/a = $ha, " * Dict(:aa => "arrangement", :ff => "pressure fl.", :af => "cross")[k])
        end
    end
    ax.axhline(0; color="k", lw=0.6); ax.set_xscale("log")
    ax.set_title("running sums of the split"); ax.set_xlabel("τ / (h/c_s)"); ax.set_ylabel("∫₀^τ C  [ℓ_S c_s]")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    out = figpath("resid_virial_split.png")
    savefig(out; dpi=200, bbox_inches="tight")
    println("wrote ", out)
end
