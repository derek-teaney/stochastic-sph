# resid_raw.jl — the raw stress data behind the set D numbers (docs/residual_plan.tex,
# sec:puzzle, fig:resid_raw).  No fits and no running integrals are drawn.
#
# From the step-accumulated Helfand moments G^xy, G^yx (rows 10, 11 of HG; the first 10% of
# each record is dropped, as in resid_puzzle.jl), per run:
#   J = ΔG/Δt_rec, the increment per record over the record interval, and
#   C_J(τ) = <J(τ) J(0)> / (A T_rel w), xy and yx averaged, so that ν = ∫_0^∞ C_J dτ;
#   <ΔG²>(τ)/(2 A T_rel w), which grows as ν τ.
# Units (the owner, 2026-12-12): lengths in h, times in t_mic = h √s_a, viscosities in
# ν_mic = h/√s_a; sets labelled by (N, f).  Errors are the standard error over runs.
#   (a) C_J against τ, linear, lags 1.. to 8 t_mic (C_J(0), which holds the white noise of
#       the stochastic step, is printed and quoted in the legend);
#   (b) τ C_J against τ, log axes, C_J averaged in log-spaced bins of lag; negative bins
#       open; τ_L = 1/(ν k_1²) and h²/(2ν) marked, with ν the running sum at 5 t_mic;
#   (c) C_J split with rows 14, 15 (the stress-sweep part of G^xy, G^yx): stress with
#       itself, the remainder with itself, and the cross term (both orders), for the
#       default fluid (the f = 1 twins of the kick, rsK_f1_twin: set D's rsD_n1 was recorded
#       before rows 13:20 existed) and for rsD_n1_f9;
#   (d) G^xy(t) of three runs of the default set, unprocessed;
#   (e) <ΔG²>/(2 A T_rel w) against τ, linear, with ν_0 τ.
# A second figure, resid_mem.png, holds the curves of the memory table: the particle
# mean-square displacement (its t → 0 limit gives v_th² = <v_x²>, its slope 4D at
# t = 1..5 gives D = ν_kin, t_mem = D/v_th², ℓ_mfp = v_th t_mem), and the Green-Kubo
# running sum of C_J against τ/t_mem, read at 5 t_mem for ν_bare; the every-step runs
# (RR_FINE) are drawn dashed on the running sum.
#
# Run (login node): julia --project=. examples/resid_raw.jl
#   RR_SETS=name:dir:label;... (default set D); RR_SPLIT=... for (c); RR_FINE=... (every-step runs)
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using Printf, Statistics, HDF5, TOML

const S = joinpath(ENV["SCRATCH"], "sph")
const DEFSETS = "rsD_n1:$S/defaults_s3box/s3box_eta0.125:(1,1);" *
                "rsD_n1_f9:$S/resid/rsD_n1_f9:(1,9);" *
                "rsD_n4_f1:$S/resid/rsD_n4_f1:(4,1);" *
                "rsD_n4_f9:$S/resid/rsD_n4_f9:(4,9)"
const DEFSPLIT = "rsK_f1_twin:$S/resid/rsK_f1_twin:(1,1);" *
                 "rsD_n1_f9:$S/resid/rsD_n1_f9:(1,9)"
const DEFFINE = "rsS_n1_f1:$S/resid/rsS_n1_f1:(1,1) every step;rsS_n4_f9:$S/resid/rsS_n4_f9:(4,9) every step"
files(dir) = sort(filter(f -> endswith(f, ".h5"), readdir(dir; join=true)))
parsesets(s) = [Tuple(String.(split(p, ":"))) for p in split(s, ";") if !isempty(p)]
const SETS = parsesets(get(ENV, "RR_SETS", DEFSETS))
const SPLIT = parsesets(get(ENV, "RR_SPLIT", DEFSPLIT))
const FINE = filter(x -> isdir(x[2]) && !isempty(files(x[2])), parsesets(get(ENV, "RR_FINE", DEFFINE)))
const TAUM = 10.0     # panels (a), (c), in t_mem
const TAUB = 50.0     # panels (b), (e), raw time (130 t_mic)
const TAUNU = 5.0     # ν for the markers: the running sum at this many t_mic
const NMEM = 5.0      # ν_bare: the running sum at this many t_mem


hassplit(f) = h5open(g -> size(g["HG"], 1) >= 16, f)
const KVREC = "rsK_f1_twin"     # the (1,1) records split into kinetic and virial
# the velocity autocorrelation runs at the same fluid (rsV, L/h = 24), for C_v² in (a), (c), (f)
const VACFSETS = Dict("(1,1)" => "$S/resid/rsV24_f1", "(1,9)" => "$S/resid/rsV24_f9")

# C_v(t)/C_v(0) on the fine grid (every step), mean over runs
function vacf_norm(dir)
    cs = map(files(dir)) do f
        h5open(f) do g
            F = read(g["vacf_fine_sums"])
            cnt = read(g["vacf_fine_count"])
            c = (F[1, :] .+ F[2, :]) ./ cnt
            (; t=read(g["vacf_fine_t"]), c=c ./ c[1])
        end
    end
    (; t=cs[1].t, c=vec(mean(reduce(hcat, [x.c for x in cs]); dims=2)))
end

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

function run_curves(f; split=false, kv=false)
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
        #
        # the remainder split into kinetic and virial: T0^xy = Σ m_x v_y is the kinetic flux of
        # both G^xy and G^yx (m_a ∥ v_a); a snapshot, averaged over the two ends of a record
        kvs = nothing
        if kv
            T0 = read(g["T0"])[2, k0:end]
            Jk = (T0[1:end-1] .+ T0[2:end]) ./ 2
            kk = zeros(nl + 1); vv = zeros(nl + 1); kvx = zeros(nl + 1)
            for (rt, rs) in ((10, 14), (11, 15))
                Jv = J(rt) .- J(rs) .- Jk
                kk .+= xcorr(Jk, Jk, nl)
                vv .+= xcorr(Jv, Jv, nl)
                kvx .+= xcorr(Jk, Jv, nl) .+ xcorr(Jv, Jk, nl)
            end
            kvs = (; kk=kk ./ 2 ./ nrm, vv=vv ./ 2 ./ nrm, kv=kvx ./ 2 ./ nrm)
        end
        toml = TOML.parsefile(replace(f, r"\.h5$" => ".toml"))
        sa = toml["numbers"]["derived"]["s_a"]
        (; CJ, τ=collect(0:nl) .* drec, D2, τD=ls .* drec, sp, kvs, nrm, cs2=a("cs2"), drec, h=a("h"), sa,
           ν0=a("etas") / a("Trel"), L, N=a("N"), λ=toml["numbers"]["fluid"]["lambda"],
           ell=toml["numbers"]["fluid"]["ell"], lls=toml["numbers"]["derived"]["ell_over_ellS"],
           Gxy=HGall[10, :], t, tp=read(g["part_t"]), msd=read(g["part_MSD"]))
    end
end

mse(M) = (vec(mean(M; dims=2)), vec(std(M; dims=2)) ./ sqrt(size(M, 2)))
stack_(rs, f) = (n = minimum(length(f(r)) for r in rs); reduce(hcat, [f(r)[1:n] for r in rs]))

# log-spaced bins of lag (in records), first record to the last lag
function logbins(nl)
    e = unique(round.(Int, exp.(range(0, log(nl), length=25))))
    [(e[i], e[i+1] - 1) for i in 1:(length(e) - 1) if e[i+1] - 1 >= e[i]]
end

# the Green-Kubo running sum per run: ν(τ_l) = Δt (Σ_{0..l} C_J − C_J(0)/2)
gk(r) = r.drec .* (cumsum(r.CJ) .- r.CJ[1] / 2)

# the memory of one set, from the particle MSD (2D, x and y summed), mean over runs:
#   v_th² = <v_x²> = lim MSD/(2t²), linear in t from the first two records;
#   D = slope of MSD/4 between t = 1 and 5; t_mem = D/v_th², ℓ_mfp = v_th t_mem, ν_kin = D
const DWIN = (1.0, 5.0)
const TMEMFIX = Dict(String(first(split(x, ":"))) => parse(Float64, last(split(x, ":")))
                     for x in split(get(ENV, "RR_TMEM", "rsD_n4_f9:0.040"), ","; keepempty=false))
function memory(rs; v2fix=nothing)
    tp = rs[1].tp
    n = minimum(length(r.msd) for r in rs)
    M = reduce(hcat, [r.msd[1:n] for r in rs])
    per = map(1:size(M, 2)) do j
        m = M[:, j]
        t1, t2 = tp[1], tp[2]
        a1, a2 = m[1] / (2t1^2), m[2] / (2t2^2)
        v2 = v2fix === nothing ? (t2 * a1 - t1 * a2) / (t2 - t1) : v2fix
        i1 = findfirst(>=(DWIN[1]), tp)
        i2 = findfirst(>=(DWIN[2]), tp)
        D = (m[i2] - m[i1]) / (4 * (tp[i2] - tp[i1]))
        (; v2, D, tmem=D / v2)
    end
    (; tp=tp[1:n], M, per)
end

R = Dict{String,Any}()
for (name, dir, lab) in SETS
    R[name] = (; rs=[run_curves(f; split=hassplit(f)) for f in files(dir)], lab)
end
RS = Dict{String,Any}()
for (name, dir, lab) in SPLIT
    RS[name] = (; rs=[run_curves(f; split=true, kv=(name == KVREC)) for f in files(dir)], lab)
end
RF = Dict{String,Any}()
for (name, dir, lab) in FINE
    RF[name] = (; rs=[run_curves(f; split=true, kv=true) for f in files(dir)], lab)
end

r0 = R[SETS[1][1]].rs[1]
const H = r0.h
const NUMIC = r0.h / sqrt(r0.sa)
const TMIC = r0.h * sqrt(r0.sa)
const K1 = 2π / r0.L[1]
const NU0 = r0.ν0
nh2 = r0.N / (r0.L[1] * r0.L[2]) * H^2
@printf("h = %.3f, s_a = %.2f, nu_mic = h/sqrt(s_a) = %.5f, t_mic = h sqrt(s_a) = %.4f = %.3f h\n",
        H, r0.sa, NUMIC, TMIC, TMIC / H)
@printf("ell/h = %.4f, ell_S/h = %.4f, lambda = (ell_S/ell)^2 = %.3f, n h^2 = %.2f, k1 h = %.3f\n",
        r0.ell / H, r0.ell / r0.lls / H, (r0.lls)^-2, nh2, K1 * H)
@printf("nu_0/nu_mic = %.4f, Delta t_rec/t_mic = %.4f\n", NU0 / NUMIC, r0.drec / TMIC)

P = Dict{String,Any}()
println("\n(N,f)      runs  C_J(0) t_mic/nu_mic  C_J(drec)  nu(5 t_mic)/nu_mic  tau_L/t_mic  h^2/(2nu)/t_mic")
for (name, _, _) in SETS
    rs = R[name].rs
    CJ = stack_(rs, r -> r.CJ)
    m, e = mse(CJ)
    τ = rs[1].τ[1:length(m)]
    drec = rs[1].drec
    G = stack_(rs, gk)
    mG, eG = mse(G)
    iν = round(Int, TAUNU * TMIC / drec) + 1
    ν = mG[iν]
    τL = 1 / (ν * K1^2)
    τh = H^2 / (2ν)
    D2 = stack_(rs, r -> r.D2)
    mD, eD = mse(D2)
    bins = logbins(length(m) - 1)
    Bτ = [mean(τ[(b[1]+1):(b[2]+1)]) for b in bins]
    BC = reduce(hcat, [[mean(CJ[(b[1]+1):(b[2]+1), j]) for b in bins] for j in 1:size(CJ, 2)])
    mB, eB = mse(BC)
    cu = NUMIC / TMIC
    @printf("%-10s %4d  %10.3f(%.0f)  %8.3f(%.0f)   %7.3f(%.0f)        %6.1f      %6.2f\n", R[name].lab, length(rs),
            m[1] / cu, 1000 * e[1] / cu, m[2] / cu, 1000 * e[2] / cu,
            ν / NUMIC, 1000 * eG[iν] / NUMIC, τL / TMIC, τh / TMIC)
    P[name] = (; τ, m, e, mG, eG, ν, τL, τh, τD=rs[1].τD[1:length(mD)], mD, eD, Bτ, mB, eB, lab=R[name].lab)
end

println("\nsplit (c): C(0) in nu_mic/t_mic, and the running sum to 5 t_mic in nu_mic")
PS = Dict{String,Any}()
for (name, _, lab) in SPLIT
    rs = RS[name].rs
    drec = rs[1].drec
    iν = round(Int, TAUNU * TMIC / drec) + 1
    out = Dict{Symbol,Any}()
    for k in (:ss, :rr, :sr)
        M = stack_(rs, r -> getfield(r.sp, k))
        m, e = mse(M)
        I = [drec * (sum(M[1:iν, j]) - M[1, j] / 2) for j in 1:size(M, 2)]
        @printf("  %-8s %s: C(0) = %8.3f(%.0f)  sum to 5 t_mic = %7.4f(%.0f)  = %5.2f(%.0f) nu_0\n", lab, k,
                m[1] * TMIC / NUMIC, 1000 * e[1] * TMIC / NUMIC, mean(I) / NUMIC,
                1e4 * std(I) / sqrt(length(I)) / NUMIC, mean(I) / NU0, 100 * std(I) / sqrt(length(I)) / NU0)
        out[k] = (; m, e)
    end
    PS[name] = (; τ=rs[1].τ, out, lab, n=length(rs))
end

# the memory table: t_mem, ℓ_mfp, ν_kin from the MSD; ν_bare = the running sum at 5 t_mem
println("\nmemory: (N,f)  v_th^2 s_a   t_mem/t_mic  ell_mfp/h  nu_kin/nu_mic  nu_bare(5 t_mem)/nu_mic  (nu_bare-nu_0)/nu_mic  ratio to ell_mfp/h")
PM = Dict{String,Any}()
# v_th² is a property of the equilibrium (the same at every (N, f)); the t → 0 limit is
# resolved only where t_mem ≫ Δt_rec, so it is taken from the first set, (1,1), for all
V2 = mean(q.v2 for q in memory(R[SETS[1][1]].rs).per)
for (name, _, _) in SETS
    rs = R[name].rs
    @printf("  %-8s  s_a <v_x^2> from its own MSD at t -> 0: %.3f\n", R[name].lab,
            r0.sa * mean(q.v2 for q in memory(rs).per))
    mm = memory(rs; v2fix=V2)
    #
    # RR_TMEM=name:t_mem/t_mic,... replaces t_mem (e.g. from the every-step runs where it is
    # shorter than a record); D, and so ν_kin, stays the one measured here
    if haskey(TMEMFIX, name)
        tfix = TMEMFIX[name] * TMIC
        mm = (; mm.tp, mm.M, per=[(; q.v2, q.D, tmem=tfix) for q in mm.per])
        @printf("  %-8s  t_mem set to %.4f t_mic (RR_TMEM)\n", R[name].lab, TMEMFIX[name])
    end
    G = stack_(rs, gk)
    drec = rs[1].drec
    per = map(enumerate(mm.per)) do (j, q)
        i = clamp(round(Int, NMEM * q.tmem / drec) + 1, 1, size(G, 1))
        νb = G[i, j]
        lm = sqrt(q.v2) * q.tmem
        (; q.v2, q.tmem, lm, νk=q.D, νb, ex=νb - NU0, rat=(νb - NU0) / NUMIC / (lm / H))
    end
    f(k) = (x = [getfield(p, k) for p in per]; (mean(x), std(x) / sqrt(length(x))))
    v2, tm, lm, νk, νb, ex, rat = f(:v2), f(:tmem), f(:lm), f(:νk), f(:νb), f(:ex), f(:rat)
    @printf("  %-8s  %6.3f(%.0f)   %7.4f(%.0f)  %7.3f(%.0f)   %7.4f(%.0f)     %7.4f(%.0f)           %7.4f(%.0f)          %6.3f(%.0f)\n",
            R[name].lab, v2[1] * r0.sa, 1000 * v2[2] * r0.sa, tm[1] / TMIC, 1e4 * tm[2] / TMIC,
            lm[1] / H, 1000 * lm[2] / H, νk[1] / NUMIC, 1e4 * νk[2] / NUMIC,
            νb[1] / NUMIC, 1e4 * νb[2] / NUMIC, ex[1] / NUMIC, 1e4 * ex[2] / NUMIC, rat[1], 1000 * rat[2])
    PM[name] = (; mm, tm=tm[1], lab=R[name].lab, G)
end
for (name, _, lab) in FINE
    rs = RF[name].rs
    G = stack_(rs, gk)
    mG, eG = mse(G)
    CJ = stack_(rs, r -> r.CJ)
    @printf("every step %-14s runs %d, Delta t = %.5f = %.4f t_mic: sum at first lags/nu_0: %s\n", lab, length(rs),
            rs[1].drec, rs[1].drec / TMIC, join([@sprintf("%.2f", mG[i] / NU0) for i in (1, 2, 3, 5, 9, 17, 33, 65)
                                                 if i <= length(mG)], " "))
    P[name] = (; τ=rs[1].τ[1:length(mG)], mG, eG, lab)
end

include(joinpath(@__DIR__, "plotsetup.jl"))
cols = Dict(SETS[i][1] => "C$(i-1)" for i in eachindex(SETS))
setlab(l) = endswith(l, " every step") ? "\$(N,f)=$(l[1:end-11])\$, every step" : "\$(N,f)=$l\$"
cu = NUMIC / TMIC                   # C_J unit
#
# the memory of a set (t_mem, ν_kin from the memory table); the twins and the every-step
# runs take those of the set D run at the same (N, f)
const MEMOF = Dict("rsK_f1_twin" => "rsD_n1", "rsS_n1_f1" => "rsD_n1", "rsS_n4_f9" => "rsD_n4_f9")
memof(name) = PM[get(MEMOF, name, name)]
νkin(name) = mean(q.D for q in memof(name).mm.per)
#
# the sound time h/c_s and the thermal speed
const CS = sqrt(r0.cs2)
const VTH = sqrt(V2)
const THC = H / CS
@printf("\nc_s = %.4f, v_th = %.4f, c_s/v_th = %.2f, h/c_s = %.3f t_mic\n", CS, VTH, CS / VTH, THC / TMIC)
VC = Dict(k => vacf_norm(d) for (k, d) in VACFSETS if isdir(d))
# a tick at h/c_s on a time axis, x in units of tu
hcstick(ax, tu; c="k") = ax.plot([THC / tu], [1.0]; marker="v", ms=7, color=c, clip_on=false,
                                 transform=ax.get_xaxis_transform(), ls="none")
# the predictions on axes C t_mem [ν_mic] against τ/t_mem
function predict!(ax, name, lab; c="k", vac=true)
    tm = memof(name).tm
    νk = νkin(name)
    x = range(0, TAUM; length=200)
    ax.plot(x, νk .* exp.(-2 .* x) ./ NUMIC; color=c, ls="--", lw=1)
    if vac && haskey(VC, lab)
        v = VC[lab]
        k = v.t .<= TAUM * tm
        ax.plot(v.t[k] ./ tm, νk .* v.c[k] .^ 2 ./ NUMIC; color=c, ls=":", lw=1.3)
    end
end
# the remainder at zero lag, C_r(0) t_mem in ν_mic
function rem0(name)
    rs = R[name].rs[1].sp === nothing ? RS[KVREC].rs : R[name].rs
    mean(r.sp.rr[1] for r in rs) * memof(name).tm / NUMIC
end

fig, axs = subplots(3, 3; figsize=(15, 12.6))

# (a), against τ/t_mem; y = C_J t_mem/ν_mic, so the area under a curve is ν/ν_mic
ax = axs[1, 1]
for (name, _, _) in SETS
    p = P[name]
    tm = PM[name].tm
    k = 2:findlast(<=(TAUM * tm), p.τ)
    cm = NUMIC / tm
    ax.fill_between(p.τ[k] ./ tm, (p.m[k] .- p.e[k]) ./ cm, (p.m[k] .+ p.e[k]) ./ cm; color=cols[name], alpha=0.25, lw=0)
    ax.plot(p.τ[k] ./ tm, p.m[k] ./ cm; color=cols[name], lw=1, marker=".", ms=3,
            label=@sprintf("%s;  at 0: %.2f, remainder %.2f", setlab(p.lab), p.m[1] / cm, rem0(name)))
    predict!(ax, name, p.lab; c=cols[name])
    hcstick(ax, tm; c=cols[name])
end
ax.plot([], []; color="k", ls="--", lw=1, label="\$\\nu_{\\rm kin}e^{-2\\tau/t_{\\rm mem}}\$")
ax.plot([], []; color="k", ls=":", lw=1.3, label="\$\\nu_{\\rm kin}[C_v(\\tau)/C_v(0)]^2\$")
ax.axhline(0; color="0.5", lw=0.8)
ax.set_xlim(0, TAUM)
ax.set_ylim(-0.03, 0.55)
ax.set_xlabel("\$\\tau/t_{\\rm mem}\$")
ax.set_ylabel("\$C_J(\\tau)\\,t_{\\rm mem}\\;[\\nu_{\\rm mic}]\$")
ax.set_title("(a) stress autocorrelation, lags \$\\geq\\Delta t_{\\rm rec}\$")
ax.legend(; fontsize=8.5, loc="upper right")

# (b) the remainder alone, τ C_r, log axes; the (1,1) curve is from the kick twins
ax = axs[1, 2]
println("\n(b) the remainder: tau C_r in nu_mic; the loop l_S^2/(8 pi nu)/nu_mic")
lS = r0.ell / r0.lls
for (name, _, _) in SETS
    rs = R[name].rs[1].sp === nothing ? RS[KVREC].rs : R[name].rs
    p = P[name]
    n = minimum(length(r.sp.rr) for r in rs)
    Cr = reduce(hcat, [r.sp.rr[1:n] for r in rs])
    τ = rs[1].τ[1:n]
    bins = logbins(n - 1)
    Bτ = [mean(τ[(b[1]+1):(b[2]+1)]) for b in bins]
    BC = reduce(hcat, [[mean(Cr[(b[1]+1):(b[2]+1), j]) for b in bins] for j in 1:size(Cr, 2)])
    mB, eB = mse(BC)
    y = Bτ .* mB ./ NUMIC
    ey = Bτ .* eB ./ NUMIC
    pos = y .> 0
    c = cols[name]
    ax.errorbar(Bτ[pos] ./ TMIC, y[pos]; yerr=ey[pos], fmt="o-", ms=3, lw=0.8, color=c, capsize=0,
                label=setlab(p.lab) * (rs === RS[KVREC].rs ? ", kick twins" : ""))
    ax.errorbar(Bτ[.!pos] ./ TMIC, -y[.!pos]; yerr=ey[.!pos], fmt="o", ms=4, mfc="none", color=c, capsize=0)
    for (τm, ls) in ((p.τL, "--"), (p.τh, ":"))
        ax.axvline(τm / TMIC; color=c, ls=ls, lw=0.9)
    end
    loop = lS^2 / (8π * p.ν) / NUMIC
    ax.plot([p.τh, p.τL] ./ TMIC, [loop, loop]; color=c, lw=2.5, alpha=0.6)
    @printf("  %-8s runs %2d  zero-lag C_r t_mic/nu_mic = %.3f (full flux %.3f)  loop = %.4f\n", p.lab, size(Cr, 2),
            mean(Cr[1, :]) / cu, p.m[1] / cu, loop)
end
hcstick(ax, TMIC)
ax.plot([], []; color="k", ls="--", label="\$\\tau_L=1/(\\nu k_1^2)\$")
ax.plot([], []; color="k", ls=":", label="\$h^2/(2\\nu)\$")
ax.plot([], []; color="k", lw=2.5, alpha=0.6, label="loop \$\\ell_S^2/(8\\pi\\nu)\$")
ax.plot([], []; color="k", marker="o", mfc="none", ls="none", label="\$-\\tau C_r\$ (negative bins)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(nothing, 130)
ax.set_ylim(1e-4, 1)
ax.set_xlabel("\$\\tau/t_{\\rm mic}\$")
ax.set_ylabel("\$\\tau\\,C_r(\\tau)\\;[\\nu_{\\rm mic}]\$")
ax.set_title("(b) the remainder alone, \$\\tau C_r\$: a \$1/\\tau\$ tail is flat")
ax.legend(; fontsize=8, loc="lower left", ncol=2)

# a split panel on the axes of (c): curves (key, colour, label), areas to TAUM t_mem
function splitpanel!(ax, τ, out, keys, tm, title)
    cm = NUMIC / tm
    k = 2:findlast(<=(TAUM * tm), τ)
    kA = 1:last(k)
    drec = τ[2] - τ[1]
    for (key, c, lab) in keys
        o = out[key]
        area = drec * (sum(o.m[kA]) - o.m[1] / 2) / NUMIC
        ax.fill_between(τ[k] ./ tm, (o.m[k] .- o.e[k]) ./ cm, (o.m[k] .+ o.e[k]) ./ cm; color=c, alpha=0.25, lw=0)
        ax.plot(τ[k] ./ tm, o.m[k] ./ cm; color=c, lw=1, marker=".", ms=3,
                label=@sprintf("%s; at 0: %.2f; area %.3f", lab, o.m[1] / cm, area))
        @printf("    %-28s zero lag C t_mem/nu_mic = %7.3f   area to %g t_mem = %7.4f nu_mic\n", lab, o.m[1] / cm, TAUM, area)
    end
    ax.axhline(0; color="0.5", lw=0.8)
    ax.set_xlim(0, TAUM)
    ax.set_xlabel("\$\\tau/t_{\\rm mem}\$  (\$t_{\\rm mic}/t_{\\rm mem}=" * @sprintf("%.2f", TMIC / tm) * "\$)")
    ax.set_ylabel("\$C(\\tau)\\,t_{\\rm mem}\\;[\\nu_{\\rm mic}]\$")
    ax.set_title(title)
    hcstick(ax, tm)
end

# (c) the split stress sweep / remainder / cross, one panel per set
println("\n(c) stress sweep / remainder / cross")
for (i, (name, _, _)) in enumerate(SPLIT)
    local ax = i == 1 ? axs[1, 3] : axs[2, 1]
    p = PS[name]
    tm = memof(name).tm
    println("  ", p.lab)
    splitpanel!(ax, p.τ, p.out, ((:ss, "C3", "stress sweep \$\\times\$ itself"), (:rr, "C0", "remainder \$\\times\$ itself"),
                                 (:sr, "C2", "cross (both orders)")), tm, "(c) the parts of \$C_J\$: $(setlab(p.lab)), $(p.n) runs")
    predict!(ax, name, p.lab)
    ax.plot([], []; color="k", ls="--", lw=1, label="\$\\nu_{\\rm kin}e^{-2\\tau/t_{\\rm mem}}\$")
    haskey(VC, p.lab) && ax.plot([], []; color="k", ls=":", lw=1.3, label="\$\\nu_{\\rm kin}[C_v/C_v(0)]^2\$")
    ax.legend(; fontsize=8, loc="upper right")
end

# (d) G^xy(t)/sqrt(2 A T_rel w) in h, three runs of the first set
ax = axs[2, 2]
rs = R[SETS[1][1]].rs
for j in 1:3
    r = rs[j]
    ax.plot(r.t ./ TMIC, r.Gxy ./ sqrt(2 * r.nrm) ./ H; lw=0.7, label="run $j")
end
ax.axvline(rs[1].t[size(rs[1].Gxy, 1) ÷ 10] / TMIC; color="0.5", ls=":", lw=0.9)
ax.set_xlabel("\$t/t_{\\rm mic}\$")
ax.set_ylabel("\$G^{xy}(t)/\\sqrt{2AT_{\\rm rel}w}\\;[h]\$")
ax.set_title("(d) \$G^{xy}(t)\$, $(setlab(R[SETS[1][1]].lab)), unprocessed")
ax.legend(; fontsize=9)

# (e)
ax = axs[2, 3]
for (name, _, _) in SETS
    p = P[name]
    ax.fill_between(p.τD ./ TMIC, (p.mD .- p.eD) ./ H^2, (p.mD .+ p.eD) ./ H^2; color=cols[name], alpha=0.25, lw=0)
    ax.plot(p.τD ./ TMIC, p.mD ./ H^2; color=cols[name], lw=1, label=setlab(p.lab))
end
τx = range(0, TAUB; length=50)
ax.plot(τx ./ TMIC, NU0 .* τx ./ H^2; color="k", ls="--", lw=1, label="\$\\nu_0\\tau\$")
ax.set_xlim(0, TAUB / TMIC); ax.set_ylim(0, nothing)
ax.set_xlabel("\$\\tau/t_{\\rm mic}\$")
ax.set_ylabel("\$\\langle\\Delta G^2\\rangle/(2AT_{\\rm rel}w)\\;[h^2]\$")
ax.set_title("(e) the Helfand moment, not divided by \$\\tau\$")
ax.legend(; fontsize=9, loc="upper left")

# (f) the remainder split into kinetic and virial
println("\n(f) kinetic / virial")
KVP = [(RF["rsS_n1_f1"].rs, "rsS_n1_f1", "(1,1)", "every step"),
       (RF["rsS_n4_f9"].rs, "rsS_n4_f9", "(4,9)", "every step"),
       (RS[KVREC].rs, KVREC, "(1,1)", "records")]
for (i, (rs, name, lab, how)) in enumerate(KVP)
    local ax = axs[3, i]
    n = minimum(length(r.kvs.kk) for r in rs)
    out = Dict{Symbol,Any}()
    for key in (:kk, :vv, :kv)
        out[key] = NamedTuple{(:m, :e)}(mse(reduce(hcat, [getfield(r.kvs, key)[1:n] for r in rs])))
    end
    println("  ", lab, " ", how, ", ", length(rs), " runs")
    splitpanel!(ax, rs[1].τ[1:n], out, ((:kk, "C1", "kinetic \$\\times\$ kinetic"), (:vv, "C4", "virial \$\\times\$ virial"),
                                        (:kv, "C2", "cross (both orders)")), memof(name).tm,
                "(f) kinetic, virial: \$(N,f)=$lab\$, $how, $(length(rs)) runs")
    predict!(ax, name, lab)
    ax.plot([], []; color="k", ls="--", lw=1, label="\$\\nu_{\\rm kin}e^{-2\\tau/t_{\\rm mem}}\$")
    haskey(VC, lab) && ax.plot([], []; color="k", ls=":", lw=1.3, label="\$\\nu_{\\rm kin}[C_v/C_v(0)]^2\$")
    ax.legend(; fontsize=8, loc="upper right")
end

fig.tight_layout()
out = figpath("resid_raw.png")
savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)

# the memory figure
fig, axs = subplots(1, 3; figsize=(15, 4.3))
for (name, _, _) in SETS
    q = PM[name]
    mm = q.mm
    c = cols[name]
    mM = vec(mean(mm.M; dims=2))
    t = mm.tp
    axs[1].plot(t ./ TMIC, r0.sa .* mM ./ (2 .* t .^ 2); color=c, lw=1, label=setlab(q.lab))
    axs[2].plot(t ./ TMIC, mM ./ (4 .* t) ./ NUMIC; color=c, lw=1, label=setlab(q.lab))
    p = P[name]
    k = 2:length(p.mG)
    x = p.τ[k] ./ q.tm
    axs[3].fill_between(x, (p.mG[k] .- p.eG[k]) ./ NUMIC, (p.mG[k] .+ p.eG[k]) ./ NUMIC; color=c, alpha=0.25, lw=0)
    axs[3].plot(x, p.mG[k] ./ NUMIC; color=c, lw=1, label=setlab(q.lab))
end
for (i, (name, _, _)) in enumerate(FINE)
    p = P[name]
    sname = replace(name, "rsS_" => "rsD_")
    tm = haskey(PM, sname) ? PM[sname].tm : PM[SETS[1][1]].tm
    sname == "rsD_n1_f1" && (tm = PM["rsD_n1"].tm)
    c = sname == "rsD_n4_f9" ? cols["rsD_n4_f9"] : cols["rsD_n1"]
    k = 2:length(p.mG)
    axs[3].plot(p.τ[k] ./ tm, p.mG[k] ./ NUMIC; color=c, lw=1.2, ls="--", label=setlab(p.lab))
end
for ax in axs[1:2]
    ax.set_xscale("log")
    ax.set_xlabel("\$t/t_{\\rm mic}\$")
    ax.axvspan(DWIN[1] / TMIC, DWIN[2] / TMIC; color="0.9", zorder=0)
end
axs[1].set_ylabel("\$s_a\\,\\langle|\\Delta x|^2\\rangle/(2t^2)\$")
axs[1].set_title("(a) MSD\$/(2t^2)\$: \$s_a v_{\\rm th}^2\$ at \$t\\to0\$")
axs[2].set_ylabel("\$\\langle|\\Delta x|^2\\rangle/(4t)\\;[\\nu_{\\rm mic}]\$")
axs[2].set_title("(b) MSD\$/(4t)\$: \$D=\\nu_{\\rm kin}\$ (shaded window)")
axs[3].axhline(NU0 / NUMIC; color="k", ls=":", lw=1, label="\$\\nu_0\$")
axs[3].axvline(NMEM; color="0.5", ls="-", lw=0.8)
axs[3].set_xscale("log")
axs[3].set_xlim(0.05, 200)
axs[3].set_ylim(0, nothing)
axs[3].set_xlabel("\$\\tau/t_{\\rm mem}\$")
axs[3].set_ylabel("\$\\sum C_J\\,\\Delta t\\;[\\nu_{\\rm mic}]\$")
axs[3].set_title("(c) Green–Kubo running sum; \$\\nu_{\\rm bare}\$ at \$5t_{\\rm mem}\$")
h3, l3 = axs[3].get_legend_handles_labels()
fig.legend(h3, l3; loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4, frameon=false)
fig.tight_layout()
out = figpath("resid_mem.png")
savefig(out; dpi=200, bbox_inches="tight")
println("wrote ", out)
