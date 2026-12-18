# tri_log.jl — item 2 of the owner's list (2026-12-17; four_particle_results.tex, sec:tri): the
# logarithm of the shear viscosity in the Green–Kubo running sum.
#
# For each set (a directory of runs with SR_RECORD_T) the running sum
#   ν(τ)/ν_0 = [Σ_{l<τ/Δt} ⟨J(l) J(0)⟩ − ½⟨J(0)²⟩] / (Δt A T_rel η_0),
# J the increment of the accumulated Helfand moment (HG rows 9:12) per record, in two shear
# channels averaged: (G^xy + G^yx)/2 and (G^xx − G^yy)/2.  The mean and the standard error
# over the runs, with the first 10% of each run dropped.
#
# The figure: ν(τ)²/ν_0² against ln(τ/t_mic), with the one-loop line
#   ν² = ν_bare² [1 + (λ_eff/4π) ln(τ/τ_0)],   λ_eff = λ (ν_0/ν_bare)²,
# i.e. a slope λν_0²/(4π) in ν², from ν_bare = ν(τ_0), τ_0 = TL_TAU0 t_mic (default 2); and the
# box cutoff τ_L = (L/2π)²/ν_bare of each set marked.  A second panel: ν(τ)/ν_0 itself.
#
# Run (login node): julia --project=. examples/tri_log.jl label=dir [label=dir ...]
#   TL_NAME (default tri_log) the figure and table base, in SR_FIGDIR.
using HDF5, Statistics, Printf, PyPlot
include(joinpath(@__DIR__, "plotsetup.jl"))

const TAU0 = parse(Float64, get(ENV, "TL_TAU0", "2"))
const NAME = get(ENV, "TL_NAME", "tri_log")

# The running sum of one run, in ν_0, at lags 0 … nl records
function gk_run(f)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        L = a("L")
        η0 = a("etas") * a("w") / a("Trel")
        norm0 = L[1] * L[2] * a("Trel") * η0
        t = read(g["t"])
        drec = t[2] - t[1]
        HG = read(g["HG"])
        HG = HG[:, (size(HG, 2) ÷ 10):end]
        chans = ((HG[10, :] .+ HG[11, :]) ./ 2, (HG[9, :] .- HG[12, :]) ./ 2)
        n = size(HG, 2) - 1
        nl = n ÷ 2
        CJ = zeros(nl + 1)
        for G in chans
            J = diff(G)
            for l in 0:nl
                s = 0.0
                @inbounds for i in 1:(n - l)
                    s += J[i+l] * J[i]
                end
                CJ[l+1] += s / (n - l) / length(chans)
            end
        end
        GK = (cumsum(CJ) .- CJ[1] / 2) ./ (drec * norm0)
        par = (L=L[1], h=a("h"), sa=a("srel0") * a("V"), lam=a("lambda"),
               nu0=a("etas") / a("Trel"), drec=drec)
        return (; τ=collect(0:nl) .* drec, GK, par)
    end
end

function load_set(dir)
    fs = sort(filter(f -> endswith(f, ".h5"), readdir(dir; join=true)))
    R = [gk_run(f) for f in fs]
    nmin = minimum(length(r.GK) for r in R)
    M = reduce(hcat, [r.GK[1:nmin] for r in R])
    return (τ=R[1].τ[1:nmin], m=vec(mean(M; dims=2)),
            e=vec(std(M; dims=2)) ./ sqrt(length(R)), n=length(R), par=R[1].par)
end

function main()
    sets = [(split(a, "=")[1], split(a, "=")[2]) for a in ARGS]
    fig, axs = subplots(1, 2; figsize=(11, 4.4))
    io = open(figpath(NAME * ".txt"), "w")
    println(io, "# set  runs  L/h  tau/t_mic  nu/nu0  err")
    for (i, (lab, dir)) in enumerate(sets)
        S = load_set(dir)
        p = S.par
        tmic = p.h * sqrt(p.sa)
        x = S.τ ./ tmic
        k = 2:length(x)
        c = "C$(i - 1)"
        Lh = p.L / p.h

        # ν(τ)² with its error, on a log axis in τ
        axs[1].fill_between(x[k], (S.m[k] .- S.e[k]) .^ 2, (S.m[k] .+ S.e[k]) .^ 2;
                            color=c, alpha=0.25, lw=0)
        axs[1].plot(x[k], S.m[k] .^ 2; color=c, lw=1.2,
                    label=@sprintf("%s, L/h = %.0f (%d runs)", lab, Lh, S.n))
        axs[2].fill_between(x[k], S.m[k] .- S.e[k], S.m[k] .+ S.e[k]; color=c, alpha=0.25, lw=0)
        axs[2].plot(x[k], S.m[k]; color=c, lw=1.2, label=@sprintf("%s, L/h = %.0f", lab, Lh))

        # the one-loop line from ν_bare = ν(τ_0), up to the box cutoff τ_L
        j0 = argmin(abs.(x .- TAU0))
        νb = S.m[j0]
        τL = (p.L / 2π)^2 / (νb * p.nu0) / tmic
        xs = exp.(range(log(TAU0), log(max(τL, 2TAU0)); length=50))
        axs[1].plot(xs, νb^2 .+ p.lam / (4π) .* log.(xs ./ TAU0); color=c, ls="--", lw=1)
        axs[1].axvline(τL; color=c, ls=":", lw=1)
        axs[2].axvline(τL; color=c, ls=":", lw=1)

        for tt in (0.5, 1, 2, 4, 8, 16, 32, 64)
            j = argmin(abs.(x .- tt))
            @printf(io, "%-16s %3d %5.1f %6.2f %.4f %.4f\n", lab, S.n, Lh, x[j], S.m[j], S.e[j])
        end
        @printf("%s: L/h = %.0f, ν_bare = ν(%g t_mic) = %.3f ν0, τ_L = %.1f t_mic, slope λ/4π = %.3f\n",
                lab, Lh, TAU0, νb, τL, p.lam / (4π))
    end
    close(io)
    for ax in axs
        ax.set_xscale("log")
        ax.set_xlabel(L"\tau / t_{\rm mic}")
        ax.legend(fontsize=9)
    end
    axs[1].set_ylabel(L"\nu(\tau)^2/\nu_0^2")
    axs[1].set_title("dashed: one loop from ν(τ0); dotted: τ_L", fontsize=10)
    axs[2].set_ylabel(L"\nu(\tau)/\nu_0")
    axs[2].axhline(1; color="k", ls=":", lw=0.8)
    tight_layout()
    out = figpath(NAME * ".png")
    savefig(out; dpi=200)
    println("wrote ", out)
end

main()
