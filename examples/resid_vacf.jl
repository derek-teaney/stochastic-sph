# resid_vacf.jl — the velocity autocorrelation of the particles against the strength of the
# residual (docs/vacf_plan.tex, the VACF runs; docs/residual_plan.tex, sec:vacf).
#
# Reads the sums of SR_RECORD_VACF (src/vacf.jl) of every run of each set, adds them over
# the runs and gives, per component (xx and yy averaged), with jackknife errors over runs:
#   C(0) s_a                    the velocity variance in units of 1/s_a
#   the split of C(0)           kernel average v̄, the rest δv, and twice their cross term
#   t_{1/2}, t_{1/e}            of C, of ⟨v̄v̄⟩ and of ⟨δvδv⟩ (each normalised to its own t = 0)
#   τ_c = ∫ C / C(0)            to the end of the coarse grid (≈ 29), and D = ∫ C
#   D_MSD                       from the late slope of the particle MSD (part_MSDx, part_MSDy)
# and compares the tail with the two-dimensional hydrodynamic form
#   C(t)/C(0) = 1 / (8π n (ν + D) t),   n = N/L²,  ν = RV_NU (in units of ν0) × ν0.
#
# Run:  julia --project=. examples/resid_vacf.jl <root with the set directories>
#       RV_SETS=rsV12_f1,...  RV_NU=rsV12_f1:2.7,...  RT_LABEL="set:label;set:label"  SR_FIGDIR=<dir>
# (RT_LABEL pairs are separated by ";" so that labels may contain commas.)
# Writes resid_vacf.png in SR_FIGDIR. Microscopic units: t_mic = h √s_a, ν_mic = h/√s_a;
# the memory time t_mem = ∫C/C(0) (= τ_c), D = C(0) t_mem.

using HDF5, Printf, Statistics, TOML

const ROOT = ARGS[1]
const SETS = String.(split(get(ENV, "RV_SETS",
    "rsV12_nv,rsV12_f1,rsV12_f4,rsV12_f9,rsV24_f1,rsV24_f9"), ","))
const LABEL = Dict(String(split(p, ":"; limit=2)[1]) => String(split(p, ":"; limit=2)[2])
                   for p in split(get(ENV, "RT_LABEL", ""), ";") if !isempty(p))
const NUH = Dict(String(split(p, ":")[1]) => parse(Float64, split(p, ":")[2])
                 for p in split(get(ENV, "RV_NU", ""), ",") if !isempty(p))

jerr(v) = sqrt((length(v) - 1) / length(v) * sum(abs2, v .- mean(v)))

function read_run(f)
    h5open(f) do g
        a = attrs(g)
        sa = TOML.parsefile(replace(f, r"\.h5$" => ".toml"))["numbers"]["derived"]["s_a"]
        h = a["h"]; L = a["L"][1]; Ly = a["L"][2]; N = a["N"]
        ν0 = a["etas"] / a["Trel"]
        F = read(g["vacf_fine_sums"]); Fc = read(g["vacf_fine_count"]); Ft = read(g["vacf_fine_t"])
        C = read(g["vacf_coarse_sums"]); Cc = read(g["vacf_coarse_count"]); Ct = read(g["vacf_coarse_t"])
        tM = read(g["part_t"]); M = (read(g["part_MSDx"]) .+ read(g["part_MSDy"])) ./ 2
        (; sa, h, L, Ly, N, ν0, F, Fc, Ft, C, Cc, Ct, tM, M)
    end
end

# per-particle, per-component correlators from sums: total, v̄v̄, δvδv, cross (v̄(t)δv(0))
function comps(S, cnt, N)
    d = 2 .* N .* cnt'
    tot = (S[1, :] .+ S[2, :])' ./ d
    bb = (S[3, :] .+ S[4, :])' ./ d
    dd = (S[5, :] .+ S[6, :])' ./ d
    bd = (S[7, :] .+ S[8, :])' ./ d
    return vec(tot), vec(bb), vec(dd), vec(bd)
end

# the two-dimensional hydrodynamic tail on the periodic box (the k = 0 mode removed):
#     C(t)/C(0) = Σ_{k≠0} exp(−(ν+D) k² t) / (2 N s_a C(0)),
# the transverse half of the fluid velocity carried by the particle; for (ν+D)k₁²t ≪ 1 it
# is 1/(8π n s_a C(0) (ν+D) t).
function hydro_tail(t, νD, r, C0)
    s = 0.0
    for i in -120:120, j in -120:120
        (i, j) == (0, 0) && continue
        k2 = (2π * i / r.L)^2 + (2π * j / r.Ly)^2
        s += exp(-νD * k2 * t)
    end
    return s / (2 * r.N * r.sa * C0)
end

trap(t, y) = sum((t[i+1] - t[i]) * (y[i+1] + y[i]) / 2 for i in 1:length(t)-1)
function tcross(t, y, lev)
    i = findfirst(<(lev), y)
    i === nothing && return NaN
    i == 1 && return t[1]
    return t[i-1] + (lev - y[i-1]) * (t[i] - t[i-1]) / (y[i] - y[i-1])
end

# the quantities of one set from sums added over a subset of its runs
function quantities(runs)
    r1 = runs[1]
    F = sum(r.F for r in runs); Fc = sum(r.Fc for r in runs)
    C = sum(r.C for r in runs); Cc = sum(r.Cc for r in runs)
    tf, bf, df, xf = comps(F, Fc, r1.N)
    tc, bc, dc, xc = comps(C, Cc, r1.N)
    C0 = tf[1]
    # the stitched correlator: fine to its end, coarse beyond
    kc = findall(>(r1.Ft[end]), r1.Ct)
    t = vcat(r1.Ft, r1.Ct[kc]); y = vcat(tf, tc[kc]) ./ C0
    yb = vcat(bf, bc[kc]) ./ bf[1]; yd = vcat(df, dc[kc]) ./ df[1]
    τc = trap(t, y)
    # MSD slope over the last half of the record
    tM = r1.tM; M = mean(r.M for r in runs)
    i0 = findfirst(>=(tM[end] / 2), tM)
    DM = (M[end] - M[i0]) / (tM[end] - tM[i0]) / 2
    return (; t, y, yb, yd, C0, fb=bf[1] / C0, fd=df[1] / C0, fx=2xf[1] / C0,
            τc, D=τc * C0, DM, th=tcross(t, y, 0.5), te=tcross(t, y, exp(-1)),
            tbe=tcross(t, yb, exp(-1)), tde=tcross(t, yd, exp(-1)))
end

res = Dict{String,Any}()
@printf("%-10s %3s %8s %6s %6s %6s %7s %7s %7s %7s %8s %8s %8s %6s\n", "set", "n", "C0 s_a",
        "v̄v̄", "δvδv", "2v̄δv", "t1/2/h", "t1/e/h", "tb/h", "td/h", "τc/h", "D/ν0", "DMSD/ν0", "L/h")
for s in SETS
    files = filter(endswith(".h5"), readdir(joinpath(ROOT, s); join=true))
    runs = [read_run(f) for f in files]
    n = length(runs)
    q = quantities(runs)
    jk = [quantities(runs[setdiff(1:n, [i])]) for i in 1:n]
    e(f) = jerr([f(x) for x in jk])
    r1 = runs[1]; h = r1.h; ν0 = r1.ν0
    res[s] = (; q, jk, r1, n, eC=e(x -> x.C0 * r1.sa), eτ=e(x -> x.τc), eD=e(x -> x.D),
              eDM=e(x -> x.DM), ey=[jerr([x.y[i] for x in jk]) for i in eachindex(q.y)])
    @printf("%-10s %3d %4.3f(%2.0f) %6.3f %6.3f %6.3f %7.3f %7.3f %7.3f %7.3f %4.3f(%2.0f) %4.2f(%2.0f) %4.2f(%2.0f) %6.1f\n",
            s, n, q.C0 * r1.sa, 1000res[s].eC, q.fb, q.fd, q.fx, q.th / h, q.te / h, q.tbe / h,
            q.tde / h, q.τc / h, 1000res[s].eτ / h, q.D / ν0, 100res[s].eD / ν0, q.DM / ν0,
            100res[s].eDM / ν0, r1.L / h)
end

# the same in microscopic units: t_mic = h √s_a, ν_mic = h/√s_a; t_mem = ∫C/C(0) (= τ_c above)
println("\nmicroscopic units: t_mic = h sqrt(s_a), nu_mic = h/sqrt(s_a); t_mem = D/C(0)")
@printf("%-10s %6s %6s %7s %11s %8s %8s %8s %8s %13s %13s %9s\n", "set", "s_a", "h", "t_mic/h",
        "t_mem/t_mic", "t1/2", "t1/e", "tb1/e", "td1/e", "D/nu_mic", "DMSD/nu_mic", "nu/nu_mic")
@printf("%-10s %6s %6s %7s %11s %8s %8s %8s %8s %13s %13s %9s\n", "", "", "", "", "",
        "/t_mic", "/t_mic", "/t_mic", "/t_mic", "", "", "")
for s in SETS
    x = res[s]; q = x.q; r1 = x.r1
    tm = r1.h * sqrt(r1.sa); nm = r1.h / sqrt(r1.sa)
    nus = haskey(NUH, s) ? @sprintf("%9.3f", NUH[s] * r1.ν0 / nm) : @sprintf("%9s", "-")
    @printf("%-10s %6.2f %6.3f %7.3f %7.3f(%2.0f) %8.4f %8.4f %8.4f %8.4f %9.3f(%2.0f) %9.3f(%2.0f) %s\n",
            s, r1.sa, r1.h, tm / r1.h, q.τc / tm, 1e3x.eτ / tm, q.th / tm, q.te / tm, q.tbe / tm,
            q.tde / tm, q.D / nm, 1e3x.eD / nm, q.DM / nm, 1e3x.eDM / nm, nus)
end

# the tail against the hydrodynamic form
println("\nthe tail: C(t)/C(0), its kernel-average part ⟨v̄v̄⟩/C(0), and the hydrodynamic tail")
for s in SETS
    haskey(NUH, s) || continue
    x = res[s]; q = x.q; r1 = x.r1
    ν = NUH[s] * r1.ν0
    for tt in (2.0, 4.0, 8.0, 16.0)
        i = argmin(abs.(q.t .- tt))
        pred = hydro_tail(q.t[i], ν + q.D, r1, q.C0)
        @printf("  %-10s t = %5.2f (t/t_mic = %5.2f)  C/C0 = %+.4f(%3.0f)  v̄v̄/C0 = %+.4f  hydro %.4f\n", s,
                q.t[i], q.t[i] / (r1.h * sqrt(r1.sa)), q.y[i], 1e4x.ey[i], q.yb[i] * q.fb, pred)
    end
end

haskey(ENV, "SR_FIGDIR") && include(joinpath(@__DIR__, "plotsetup.jl"))
if haskey(ENV, "SR_FIGDIR")
    fig, axs = subplots(1, 3; figsize=(13, 4.2))
    cols = ["k"; ["C$j" for j in 0:9]]
    for (i0, s) in enumerate(SETS)
        i = mod1(i0, length(cols))
        x = res[s]; q = x.q; tm = x.r1.h * sqrt(x.r1.sa)   # t_mic = h √s_a
        lab = get(LABEL, s, s)
        ax = axs[1]
        ax.plot(q.t ./ tm, q.y; color=cols[i], label=lab)
        # the tail as (t/t_mic) C(t)/C(0), so that a 1/t tail is flat; blocks of 8 coarse lags
        ax = axs[2]
        k = findall(τ -> 0.4 < τ, q.t)
        nb = length(k) ÷ 8
        tb = [mean(q.t[k[(8j-7):8j]]) for j in 1:nb]
        yb = [mean(q.t[k[(8j-7):8j]] .* q.y[k[(8j-7):8j]]) for j in 1:nb]
        eb = [jerr([mean(q.t[k[(8j-7):8j]] .* z.y[k[(8j-7):8j]]) for z in x.jk]) for j in 1:nb]
        ax.errorbar(tb ./ tm, yb ./ tm; yerr=eb ./ tm, color=cols[i], fmt="o-", ms=2.5, lw=0.8, capsize=1.5)
        if haskey(NUH, s)
            ν = NUH[s] * x.r1.ν0
            tt = range(0.4, q.t[end]; length=40)
            ax.plot(tt ./ tm, tt ./ tm .* [hydro_tail(τ, ν + q.D, x.r1, q.C0) for τ in tt];
                    color=cols[i], ls="--", lw=1)
        end
        ax = axs[3]
        if s in ("rsV12_f1", "rsV12_f9", "rsV12_nv")
            ax.plot(q.t ./ tm, q.yb; color=cols[i], ls="-", label=lab * L", $\langle\bar v\bar v\rangle$")
            ax.plot(q.t ./ tm, q.yd; color=cols[i], ls=":", label=lab * L", $\langle\delta v\delta v\rangle$")
        end
    end
    axs[1].set_xlim(0, 2); axs[1].set_ylim(-0.1, 1.02); axs[1].axhline(0; color="0.6", lw=0.6)
    axs[1].set_xlabel(L"$t/t_{\rm mic}$"); axs[1].set_ylabel(L"$C(t)/C(0)$")
    axs[1].set_title("(a) velocity autocorrelation")
    axs[2].set_xscale("log"); axs[2].set_ylim(-0.031, 0.031); axs[2].axhline(0; color="0.6", lw=0.6)
    axs[2].set_xlabel(L"$t/t_{\rm mic}$"); axs[2].set_ylabel(L"$(t/t_{\rm mic})\,C(t)/C(0)$")
    axs[2].set_title("(b) the tail; dashed: the hydrodynamic tail")
    axs[3].set_xlim(0, 2); axs[3].set_ylim(-0.1, 1.02); axs[3].axhline(0; color="0.6", lw=0.6)
    axs[3].set_xlabel(L"$t/t_{\rm mic}$"); axs[3].set_ylabel("normalised to 1 at \$t=0\$")
    axs[3].set_title("(c) kernel average and remainder, \$L/h=12\$")
    axs[1].legend(; loc="upper left", bbox_to_anchor=(0, -0.26), ncol=2, fontsize=9)
    axs[3].legend(; loc="upper left", bbox_to_anchor=(0, -0.26), ncol=1, fontsize=9)
    tight_layout()
    out = joinpath(ENV["SR_FIGDIR"], "resid_vacf.png")
    savefig(out; dpi=200, bbox_inches="tight")
    println("wrote ", out)
end
