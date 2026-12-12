# resid_kick.jl — the response to a shear kick and to a step strain (docs/vacf_plan.tex,
# sec:kick; docs/residual_plan.tex, sec:kick).
#
# Each kicked run has a twin with the same seed and no kick (src/kick.jl).  For the kicked
# modes n (q = 2πn/L_y) the record is S_n(t) = Σ_a m_{x,a} sin(q y_a), every step.
#
# Two estimators of the mean response, each averaged over the pairs:
#     D(t) = S_kick − S_twin   (the noise cancels while the twins stay together)
#     K(t) = S_kick            (the plain average; equilibrium mean zero)
# At each time the one with the smaller jackknife error is used.  R(t) = response / D(0).
#
# The running viscosity over windows [t1, t2] of the time:
#     ν_q = − ln[R(t2)/R(t1)] / (q² (t2 − t1)),   in units of ν0 = (η/s)/T_rel,
# kept while R(t1) > KK_RMIN (default 0.08).
#
# The step strain: the response S_strain − S_twin in units of the kick's D(0) per unit ε,
# i.e. as a velocity in units of the kick amplitude.
#
# Run:  julia --project=. examples/resid_kick.jl <root>
#       KK_SETS=f1,f4,f9,...  (tags: rsK_<tag>_kick and rsK_<tag>_twin)  SR_FIGDIR=<dir>

using HDF5, Printf, Statistics

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "KK_SETS", "f1,f1_kick005,f4,f9,e50_f1"), ","))
const RMIN = parse(Float64, get(ENV, "KK_RMIN", "0.08"))
const EDGES = [0.0, 0.007, 0.014, 0.028, 0.057, 0.11, 0.23, 0.45, 0.9, 1.8, 3.6, 7.2, 14.4, 28.8, 57.6]

jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))

function read_kick(f)
    h5open(f) do g
        a = attrs(g)
        (; t=read(g["kick_t"]), S=read(g["kick_S"]), q=read(g["kick_q"]),
         ν0=a["etas"] / a["Trel"], h=a["h"])
    end
end

seed(f) = parse(Int, match(r"_r(\d+)\.h5$", f).captures[1])

# the pairs (kick, twin) of one set, matched by seed, cut to the common length
function pairs(kicktag, twintag)
    dk = joinpath(ROOT, "rsK_" * kicktag)
    dt = joinpath(ROOT, "rsK_" * twintag)
    fk = Dict(seed(f) => f for f in readdir(dk; join=true) if endswith(f, ".h5"))
    ft = Dict(seed(f) => f for f in readdir(dt; join=true) if endswith(f, ".h5"))
    out = []
    for s in sort(collect(intersect(keys(fk), keys(ft))))
        k = read_kick(fk[s])
        w = read_kick(ft[s])
        n = min(length(k.t), length(w.t))
        push!(out, (; t=k.t[1:n], Sk=k.S[:, 1:n], St=w.S[:, 1:n], q=k.q, ν0=k.ν0, h=k.h))
    end
    n = minimum(length(p.t) for p in out)
    return [(; p..., t=p.t[1:n], Sk=p.Sk[:, 1:n], St=p.St[:, 1:n]) for p in out]
end

# the response of mode i averaged over a subset of the pairs: (D, K) normalised by D(0)
function response(ps, i)
    D = mean(p.Sk[i, :] .- p.St[i, :] for p in ps)
    K = mean(p.Sk[i, :] for p in ps)
    return D ./ D[1], K ./ D[1]
end

# the combined estimate and its jackknife error at every time
function combined(ps, i)
    n = length(ps)
    D, K = response(ps, i)
    jk = [response(ps[setdiff(1:n, [j])], i) for j in 1:n]
    eD = [jerr([x[1][l] for x in jk]) for l in eachindex(D)]
    eK = [jerr([x[2][l] for x in jk]) for l in eachindex(K)]
    useD = eD .<= eK
    R = ifelse.(useD, D, K)
    Rjk = [ifelse.(useD, x[1], x[2]) for x in jk]
    return R, Rjk, ifelse.(useD, eD, eK), useD
end

# ν_q over the windows of EDGES
function running(t, R, Rjk, q, ν0)
    tm = Float64[]; v = Float64[]; e = Float64[]
    for w in 1:length(EDGES)-1
        i1 = findfirst(>=(EDGES[w]), t)
        i2 = findlast(<=(EDGES[w+1]), t)
        (i1 === nothing || i2 === nothing || i2 <= i1) && continue
        R[i1] > RMIN && R[i2] > RMIN / 2 || continue
        f(r) = r[i2] / r[i1] > 0 ? -log(r[i2] / r[i1]) / (q^2 * (t[i2] - t[i1])) / ν0 : NaN
        push!(tm, sqrt(max(t[i1], t[2]) * t[i2]))
        push!(v, f(R))
        push!(e, jerr(filter(isfinite, [f(r) for r in Rjk])))
    end
    return tm, v, e
end

res = Dict{String,Any}()
for s in SETS
    twin = replace(s, r"_kick\d+$" => "") * "_twin"
    kick = occursin(r"_kick\d+$", s) ? s : s * "_kick"
    isdir(joinpath(ROOT, "rsK_" * kick)) || (println("no ", kick); continue)
    ps = pairs(kick, twin)
    p1 = ps[1]
    println("\n== ", kick, " against ", twin, "  (", length(ps), " pairs, t to ",
            round(p1.t[end]; digits=1), ")")
    res[s] = []
    for i in eachindex(p1.q)
        R, Rjk, eR, useD = combined(ps, i)
        lastD = findfirst(!, useD)
        tm, v, e = running(p1.t, R, Rjk, p1.q[i], p1.ν0)
        push!(res[s], (; qh=p1.q[i] * p1.h, t=p1.t, R, eR, tm, v, e))
        @printf("  qh = %.2f: twin difference used to t = %.3f\n", p1.q[i] * p1.h,
                lastD === nothing ? p1.t[end] : p1.t[lastD])
        for j in eachindex(tm)
            @printf("     t ≈ %7.3f  ν_q/ν0 = %6.2f(%3.0f)\n", tm[j], v[j], 100e[j])
        end
    end
end

# the step strain against its twin, as a velocity in units of the kick amplitude
for (st, kk) in (("f1", "f1"), ("f9", "f9"))
    d = joinpath(ROOT, "rsK_" * st * "_strain")
    isdir(d) || continue
    ps = pairs(st * "_strain", st * "_twin")
    pk = pairs(kk * "_kick", kk * "_twin")
    println("\n== step strain ", st, " (γ = 0.02), ⟨S_strain − S_twin⟩ / (D_kick(0)/ε)")
    res["strain_" * st] = []
    for i in eachindex(ps[1].q)
        D0 = mean(p.Sk[i, 1] - p.St[i, 1] for p in pk) / 0.02
        X = [p.Sk[i, :] .- p.St[i, :] for p in ps]
        m = mean(X) ./ D0
        e = [jerr([mean(X[setdiff(1:length(X), [j])])[l] for j in eachindex(X)]) for l in eachindex(m)] ./ D0
        push!(res["strain_"*st], (; qh=ps[1].q[i] * ps[1].h, t=ps[1].t, m, e))
        for tt in (0.0, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
            l = argmin(abs.(ps[1].t .- tt))
            @printf("  qh = %.2f  t = %5.2f  δv/ε_kick-units = %+.4f(%4.0f)\n", ps[1].q[i] * ps[1].h,
                    ps[1].t[l], m[l], 1e4e[l])
        end
    end
end

haskey(ENV, "SR_FIGDIR") && include(joinpath(@__DIR__, "plotsetup.jl"))
if haskey(ENV, "SR_FIGDIR")
    fig, axs = subplots(1, 3; figsize=(13, 4.2))
    cols = Dict("f1" => "C0", "f1_kick005" => "C9", "f4" => "C1", "f9" => "C2", "e50_f1" => "C3",
                "e50_f9" => "C4")
    lss = ["-", "--", ":"]
    # the equilibrium shear modes of set D at qh = 0.26 (fit to c/c(0) > 0.3), sec:item4
    for (s, v) in (("f1", 3.97), ("f9", 2.89), ("e50_f1", 1.26))
        axs[2].axhline(v; color=cols[s], lw=2, alpha=0.3)
    end
    for s in SETS
        haskey(res, s) || continue
        for (i, r) in enumerate(res[s])
            k = findall(>(0.02), r.R)
            axs[1].plot(r.t[k], r.R[k]; color=cols[s], ls=lss[i], lw=1,
                        label=i == 1 ? s : nothing)
            # (b) only the windows resolved to 1.5 ν0, modes n = 1, 2
            k2 = findall(j -> isfinite(r.e[j]) && r.e[j] < 1.5, eachindex(r.tm))
            if i <= 2 && !isempty(k2)
                axs[2].errorbar(r.tm[k2] .* (1 + 0.04 * (i - 1)), r.v[k2]; yerr=r.e[k2],
                                color=cols[s], fmt=(i == 1 ? "o" : "s") * lss[i], ms=3, lw=0.8,
                                capsize=1.5)
            end
        end
    end
    for st in ("f1", "f9")
        haskey(res, "strain_" * st) || continue
        for (i, r) in enumerate(res["strain_"*st])
            k = 1:8:length(r.t)
            axs[3].fill_between(r.t[k], r.m[k] .- r.e[k], r.m[k] .+ r.e[k]; color=cols[st],
                                alpha=0.15, lw=0)
            axs[3].plot(r.t[k], r.m[k]; color=cols[st], ls=lss[i], lw=1,
                        label=@sprintf("%s, \$qh=%.2f\$", st, r.qh))
        end
    end
    axs[1].set_yscale("log"); axs[1].set_ylim(0.02, 1.05); axs[1].set_xlim(0, 30)
    axs[1].set_xlabel(L"$t$"); axs[1].set_ylabel(L"$R(t)=\delta M_x(q,t)/\delta M_x(q,0)$")
    axs[1].set_title("(a) the kicked modes; solid, dashed, dotted: \$n=1,2,3\$")
    axs[2].set_xscale("log"); axs[2].set_xlabel(L"$t$"); axs[2].set_ylabel(L"$\nu_q(t)/\nu_0$")
    axs[2].set_ylim(0, 6); axs[2].set_title("(b) \$\\nu_q(t)\$; circles \$n=1\$, squares \$n=2\$")
    axs[3].set_xlim(0, 15); axs[3].axhline(0; color="0.6", lw=0.6)
    axs[3].set_xlabel(L"$t$"); axs[3].set_ylabel("response / kick per unit amplitude")
    axs[3].set_title("(c) step strain \$\\gamma=0.02\$")
    axs[1].legend(; loc="upper left", bbox_to_anchor=(0, -0.18), ncol=3, fontsize=9)
    axs[3].legend(; loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2, fontsize=9)
    tight_layout()
    out = joinpath(ENV["SR_FIGDIR"], "resid_kick.png")
    savefig(out; dpi=200, bbox_inches="tight")
    println("wrote ", out)
end
