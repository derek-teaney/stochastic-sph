# resid_raw.jl — the raw stress data behind the set D numbers (docs/residual_plan.tex,
# sec:puzzle, fig:resid_raw).  No fits and no running integrals are drawn.
#
# From the step-accumulated Helfand moments G^xy, G^yx (rows 10, 11 of HG; the first 10% of
# each record is dropped, as in resid_puzzle.jl), per run:
#   J = ΔG/Δt_rec, the increment per record over the record interval, and
#   C_J(τ) = <J(τ) J(0)> / (A T_rel w), xy and yx averaged, so that ν = ∫_0^∞ C_J dτ;
#   <ΔG²>(τ)/(2 A T_rel w), which grows as ν τ.
# Viscosities are in ν_mic = h/√s_a, times and lengths in h.  Errors are the standard error
# of the mean over runs.
#   (a) C_J against τ, linear, lags 1.. to τ = 3 (C_J(0), which holds the white noise of the
#       stochastic step, is printed and quoted in the legend);
#   (b) τ C_J against τ, log axes, C_J averaged in log-spaced bins of lag; negative bins
#       open; τ_L = 1/(ν k_1²) and h²/(2ν) marked, with ν the running integral at τ = 2;
#   (c) C_J split with rows 14, 15 (the stress-sweep part of G^xy, G^yx): stress with
#       itself, the remainder with itself, and the cross term (both orders), for the
#       default fluid (the f = 1 twins of the kick, rsK_f1_twin: set D's rsD_n1 was recorded
#       before rows 13:20 existed) and for rsD_n1_f9;
#   (d) G^xy(t) of three runs of the default set, unprocessed;
#   (e) <ΔG²>/(2 A T_rel w) against τ, linear, with ν_0 τ.
#
# Run (login node): julia --project=. examples/resid_raw.jl
#   RR_SETS=name:dir:label,... (default set D); RR_SPLIT=name:dir:label,... for (c)
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using Printf, Statistics, HDF5, TOML

const S = joinpath(ENV["SCRATCH"], "sph")
const DEFSETS = "rsD_n1:$S/defaults_s3box/s3box_eta0.125:N=1 f=1 (default)," *
                "rsD_n1_f9:$S/resid/rsD_n1_f9:N=1 f=9," *
                "rsD_n4_f1:$S/resid/rsD_n4_f1:N=4 f=1," *
                "rsD_n4_f9:$S/resid/rsD_n4_f9:N=4 f=9"
const DEFSPLIT = "rsK_f1_twin:$S/resid/rsK_f1_twin:N=1 f=1 (default)," *
                 "rsD_n1_f9:$S/resid/rsD_n1_f9:N=1 f=9"
parsesets(s) = [Tuple(String.(split(p, ":"))) for p in split(s, ",") if !isempty(p)]
const SETS = parsesets(get(ENV, "RR_SETS", DEFSETS))
const SPLIT = parsesets(get(ENV, "RR_SPLIT", DEFSPLIT))
const TAUA = 3.0      # panel (a), raw time
const TAUB = 50.0     # panels (b), (e)
const TAUNU = 2.0     # ν for the markers: the running integral at this τ

files(dir) = sort(filter(f -> endswith(f, ".h5"), readdir(dir; join=true)))

# <x(i+l) y(i)> over i, l = 0..nl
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

function run_curves(f; split=false)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        L = a("L")
        A = L[1] * L[2]
        nrm = A * a("Trel") * a("w")
        t = read(g["t"])
        drec = t[2] - t[1]
        HGall = read(g["HG"])
        k0 = size(HGall, 2) ÷ 10
        HG = HGall[:, k0:end]
        nk = size(HG, 2)
        nl = min(round(Int, TAUB / drec), nk ÷ 2)
        J(r) = diff(HG[r, :]) ./ drec
        CJ = (xcorr(J(10), J(10), nl) .+ xcorr(J(11), J(11), nl)) ./ 2 ./ nrm
        # <ΔG²>(l)/(2 A T w), every 4th lag
        ls = collect(4:4:nl)
        D2 = [(mean(abs2, HG[10, (l+1):end] .- HG[10, 1:(end-l)]) +
               mean(abs2, HG[11, (l+1):end] .- HG[11, 1:(end-l)])) / 2 / (2 * nrm) for l in ls]
        sp = nothing
        if split
            size(HG, 1) >= 16 || error("$f has no rows 13:16")
            ss = zeros(nl + 1); rr = zeros(nl + 1); sr = zeros(nl + 1)
            for (rt, rs) in ((10, 14), (11, 15))
                Js = J(rs)
                Jr = J(rt) .- Js
                ss .+= xcorr(Js, Js, nl)
                rr .+= xcorr(Jr, Jr, nl)
                sr .+= xcorr(Js, Jr, nl) .+ xcorr(Jr, Js, nl)
            end
            sp = (; ss=ss ./ 2 ./ nrm, rr=rr ./ 2 ./ nrm, sr=sr ./ 2 ./ nrm)
        end
        toml = TOML.parsefile(replace(f, r"\.h5$" => ".toml"))
        sa = toml["numbers"]["derived"]["s_a"]
        (; CJ, τ=collect(0:nl) .* drec, D2, τD=ls .* drec, sp, drec, h=a("h"), sa,
           ν0=a("etas") / a("Trel"), L, N=a("N"), λ=toml["numbers"]["fluid"]["lambda"],
           ell=toml["numbers"]["fluid"]["ell"], lls=toml["numbers"]["derived"]["ell_over_ellS"],
           Gxy=HGall[10, :], t)
    end
end

mse(M) = (vec(mean(M; dims=2)), vec(std(M; dims=2)) ./ sqrt(size(M, 2)))
stack_(rs, f) = (n = minimum(length(f(r)) for r in rs); reduce(hcat, [f(r)[1:n] for r in rs]))

# log-spaced bins of lag (in records), first record to TAUB
function logbins(drec, nl)
    e = unique(round.(Int, exp.(range(0, log(nl), length=25))))
    [(e[i], e[i+1] - 1) for i in 1:(length(e) - 1) if e[i+1] - 1 >= e[i]]
end

R = Dict{String,Any}()
for (name, dir, lab) in SETS
    rs = [run_curves(f) for f in files(dir)]
    R[name] = (; rs, lab)
end
RS = Dict{String,Any}()
for (name, dir, lab) in SPLIT
    rs = [run_curves(f; split=true) for f in files(dir)]
    RS[name] = (; rs, lab)
end

r0 = R[SETS[1][1]].rs[1]
const H = r0.h
const NUMIC = r0.h / sqrt(r0.sa)
const K1 = 2π / r0.L[1]
nh2 = r0.N / (r0.L[1] * r0.L[2]) * H^2
@printf("h = %.3f, s_a = %.1f, nu_mic = h/sqrt(s_a) = %.5f, nu_0/nu_mic = %.4f\n", H, r0.sa, NUMIC, r0.ν0 / NUMIC)
@printf("ell/h = %.4f, ell_S/h = %.4f, lambda = %.3f, n h^2 = %.2f, k1 h = %.3f, drec/h = %.3f\n",
        r0.ell / H, r0.ell / r0.lls / H, r0.λ, nh2, K1 * H, r0.drec / H)

P = Dict{String,Any}()
println("\nset                 runs  C_J(0)h/nu_mic   C_J(drec)        nu(tau=2)/nu_mic  tau_L/h  h^2/(2nu)/h")
for (name, _, _) in SETS
    rs = R[name].rs
    CJ = stack_(rs, r -> r.CJ)
    m, e = mse(CJ)
    τ = rs[1].τ[1:length(m)]
    drec = rs[1].drec
    # running integral per run at TAUNU, then mean
    iν = round(Int, TAUNU / drec) + 1
    νr = [drec * (sum(CJ[1:iν, j]) - CJ[1, j] / 2) for j in 1:size(CJ, 2)]
    ν = mean(νr)
    τL = 1 / (ν * K1^2)
    τh = H^2 / (2ν)
    D2 = stack_(rs, r -> r.D2)
    mD, eD = mse(D2)
    # log bins of C_J, per run, then mean
    bins = logbins(drec, length(m) - 1)
    Bτ = [mean(τ[(b[1]+1):(b[2]+1)]) for b in bins]
    BC = reduce(hcat, [[mean(CJ[(b[1]+1):(b[2]+1), j]) for b in bins] for j in 1:size(CJ, 2)])
    mB, eB = mse(BC)
    @printf("%-18s %4d  %8.4f(%.0f)  %8.3f(%.0f)   %7.3f(%.0f)      %6.1f   %6.2f\n", name, length(rs),
            m[1] * H / NUMIC, 1e4 * e[1] * H / NUMIC, m[2] * H / NUMIC, 1000 * e[2] * H / NUMIC,
            ν / NUMIC, 1000 * std(νr) / sqrt(length(νr)) / NUMIC, τL / H, τh / H)
    P[name] = (; τ, m, e, ν, τL, τh, τD=rs[1].τD[1:length(mD)], mD, eD, Bτ, mB, eB, lab=R[name].lab)
end
println("\nsplit (c): C_J(0) and the integral to tau = 2, in nu_mic (h/nu_mic for C_J(0))")
PS = Dict{String,Any}()
for (name, _, lab) in SPLIT
    rs = RS[name].rs
    drec = rs[1].drec
    iν = round(Int, TAUNU / drec) + 1
    out = Dict{Symbol,Any}()
    for k in (:ss, :rr, :sr)
        M = stack_(rs, r -> getfield(r.sp, k))
        m, e = mse(M)
        I = [drec * (sum(M[1:iν, j]) - M[1, j] / 2) for j in 1:size(M, 2)]
        @printf("  %-14s %s: C(0) = %9.4f(%.0f)  int to 2 = %7.3f(%.0f)\n", name, k, m[1] * H / NUMIC,
                1e4 * e[1] * H / NUMIC, mean(I) / NUMIC, 1000 * std(I) / sqrt(length(I)) / NUMIC)
        out[k] = (; m, e)
    end
    PS[name] = (; τ=rs[1].τ, out, lab, n=length(rs))
end

include(joinpath(@__DIR__, "plotsetup.jl"))
cols = Dict(SETS[i][1] => "C$(i-1)" for i in eachindex(SETS))
fig, axs = subplots(2, 3; figsize=(15, 8.6))
xu = H                      # time unit
yu = NUMIC / H              # C_J unit

# (a)
ax = axs[1, 1]
for (name, _, _) in SETS
    p = P[name]
    k = 2:findlast(<=(TAUA), p.τ)
    ax.fill_between(p.τ[k] ./ xu, (p.m[k] .- p.e[k]) ./ yu, (p.m[k] .+ p.e[k]) ./ yu; color=cols[name], alpha=0.25, lw=0)
    ax.plot(p.τ[k] ./ xu, p.m[k] ./ yu; color=cols[name], lw=1,
            label=@sprintf("%s;  \$C_J(0)=%.2f\$", p.lab, p.m[1] / yu))
end
ax.axhline(0; color="0.5", lw=0.8)
ax.set_xlim(0, TAUA / xu)
ax.set_xlabel("\$\\tau/h\$")
ax.set_ylabel("\$C_J(\\tau)\\;[\\nu_{\\rm mic}/h]\$")
ax.set_title("(a) stress autocorrelation, lags \$\\geq\\Delta t_{\\rm rec}\$")
ax.legend(; fontsize=9, loc="upper right")

# (b)
ax = axs[1, 2]
for (name, _, _) in SETS
    p = P[name]
    y = p.Bτ .* p.mB ./ NUMIC
    ey = p.Bτ .* p.eB ./ NUMIC
    pos = y .> 0
    ax.errorbar(p.Bτ[pos] ./ xu, y[pos]; yerr=ey[pos], fmt="o-", ms=3, lw=0.8, color=cols[name], capsize=0)
    ax.errorbar(p.Bτ[.!pos] ./ xu, -y[.!pos]; yerr=ey[.!pos], fmt="o", ms=4, mfc="none", color=cols[name], capsize=0)
    for (τm, ls) in ((p.τL, "--"), (p.τh, ":"))
        ax.axvline(τm / xu; color=cols[name], ls=ls, lw=0.9)
    end
end
ax.plot([], []; color="k", ls="--", label="\$\\tau_L=1/(\\nu k_1^2)\$")
ax.plot([], []; color="k", ls=":", label="\$h^2/(2\\nu)\$")
ax.plot([], []; color="k", marker="o", mfc="none", ls="none", label="\$-\\tau C_J\$ (negative bins)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("\$\\tau/h\$")
ax.set_ylabel("\$\\tau\\,C_J(\\tau)\\;[\\nu_{\\rm mic}]\$")
ax.set_title("(b) \$\\tau C_J\$: a \$1/\\tau\$ tail is flat")
ax.legend(; fontsize=9, loc="lower left")

# (c) the split, one panel per set
for (i, (name, _, _)) in enumerate(SPLIT)
    local ax = i == 1 ? axs[1, 3] : axs[2, 1]
    p = PS[name]
    k = 2:findlast(<=(TAUA / 2), p.τ)
    for (key, c, lab) in ((:ss, "C3", "stress sweep \$\\times\$ itself"),
                          (:rr, "C0", "remainder \$\\times\$ itself"),
                          (:sr, "C2", "cross (both orders)"))
        o = p.out[key]
        ax.fill_between(p.τ[k] ./ xu, (o.m[k] .- o.e[k]) ./ yu, (o.m[k] .+ o.e[k]) ./ yu; color=c, alpha=0.25, lw=0)
        ax.plot(p.τ[k] ./ xu, o.m[k] ./ yu; color=c, lw=1, label=@sprintf("%s; at 0: %.3f", lab, o.m[1] / yu))
    end
    ax.axhline(0; color="0.5", lw=0.8)
    ax.set_xlim(0, TAUA / 2 / xu)
    ax.set_xlabel("\$\\tau/h\$")
    ax.set_ylabel("\$C_J(\\tau)\\;[\\nu_{\\rm mic}/h]\$")
    ax.set_title("(c) the parts of \$C_J\$: $(p.lab), $(p.n) runs")
    ax.legend(; fontsize=9, loc="upper right")
end

# (d) G^xy(t), three runs of the first set
ax = axs[2, 2]
rs = R[SETS[1][1]].rs
for j in 1:3
    r = rs[j]
    ax.plot(r.t ./ xu, r.Gxy; lw=0.7, label="run $j")
end
ax.axvline(rs[1].t[size(rs[1].Gxy, 1) ÷ 10] / xu; color="0.5", ls=":", lw=0.9)
ax.set_xlabel("\$t/h\$")
ax.set_ylabel("\$G^{xy}(t)\$ (code units)")
ax.set_title("(d) \$G^{xy}(t)\$, $(R[SETS[1][1]].lab), unprocessed")
ax.legend(; fontsize=9)

# (e)
ax = axs[2, 3]
for (name, _, _) in SETS
    p = P[name]
    ax.fill_between(p.τD ./ xu, (p.mD .- p.eD) ./ (NUMIC * H), (p.mD .+ p.eD) ./ (NUMIC * H); color=cols[name], alpha=0.25, lw=0)
    ax.plot(p.τD ./ xu, p.mD ./ (NUMIC * H); color=cols[name], lw=1, label=p.lab)
end
τx = range(0, TAUB; length=50)
ax.plot(τx ./ xu, r0.ν0 .* τx ./ (NUMIC * H); color="k", ls="--", lw=1, label="\$\\nu_0\\tau\$")
ax.set_xlim(0, TAUB / xu); ax.set_ylim(0, nothing)
ax.set_xlabel("\$\\tau/h\$")
ax.set_ylabel("\$\\langle\\Delta G^2\\rangle/(2AT_{\\rm rel}w)\\;[\\nu_{\\rm mic}h]\$")
ax.set_title("(e) the Helfand moment, not divided by \$\\tau\$")
ax.legend(; fontsize=9, loc="upper left")

fig.tight_layout()
out = figpath("resid_raw.png")
savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)
