# helfand_parts.jl — item 4 of the owner's list (2026-12-17; docs/helfand_moments.tex, sec:parts):
# the Helfand moment in parts, from the rows accumulated with SR_RECORD_PARTS (HG rows 21:45;
# src/hmc.jl, HP_ROWS).
#
# For each set (a directory of runs):
#   the balance: the total (rows 9:12) against kinetic + arrangement + fluctuations + other +
#     moves, per run, relative to the largest part;
#   the energy from eq. id3: E = [Δ(G_kin^xx + G_kin^yy) + 2 Δ(Σ P V)] / Δt per record, which
#     must be constant (its spread over the records is printed);
#   three channels, each a combination c of the four components:
#     xy      (G^xy + G^yx)/2,
#     normal  (G^xx − G^yy)/2,
#     bulk    (G^xx + G^yy)/2 − E t/2 less the drift of the virial: by eq. id3 the trace grows at
#             E/2 + Σ_a P_a V_a Δ_a^ii/2, and Δ^ii has a mean (h is fixed), so E t/2 alone does
#             not remove the drift; the kinetic part less E t/2 exactly, the arrangement and
#             fluctuation parts less their mean rate over the run; the moves are traceless;
#   for each pair of parts A, B the Helfand curve ⟨ΔA ΔB⟩ / (2τ A T_rel η_0), in ν_0, the mean
#     over origins and runs with the standard error over runs.  The diagonal terms are the parts,
#     twice the off-diagonal ones the cross terms; all add up to the total;
#   the energy moment G_E (rows 42:45) and the boost charge K = G_E − t P (P the total momentum,
#     HG rows 7:8): the variance of its increment against the lag.
#
# Figures (SR_FIGDIR): <name>_raw.png, the accumulated parts of one run against t (the raw
# curves); <name>.png, the Helfand curves of each channel (parts, cross terms, total, and the
# sum of the parts) and the variance of ΔK.  Table: <name>.txt.
#
# Run (login node): julia --project=. examples/helfand_parts.jl label=dir [label=dir ...]
#   HP_NAME (default helfand_parts).
using HDF5, Statistics, Printf, PyPlot
include(joinpath(@__DIR__, "plotsetup.jl"))

const NAME = get(ENV, "HP_NAME", "helfand_parts")
const PARTS = ("kinetic", "arrangement", "fluctuations", "other", "moves")
const LAGS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)          # in t_mic

# The four components (xx, xy, yx, yy) of each part, rows of HG
const ROWS = Dict("kinetic" => 21:24, "arrangement" => 25:28, "fluctuations" => 29:32,
                  "other" => 33:36, "moves" => 37:40)

chan_xy(G) = (G[2, :] .+ G[3, :]) ./ 2
chan_nd(G) = (G[1, :] .- G[4, :]) ./ 2
chan_tr(G) = (G[1, :] .+ G[4, :]) ./ 2

function read_run(f)
    h5open(f) do g
        at = attributes(g)
        a(k) = read(at[k])
        HG = read(g["HG"])
        t = read(g["t"])
        L = a("L")
        η0 = a("etas") * a("w") / a("Trel")
        par = (A=L[1] * L[2], norm0=L[1] * L[2] * a("Trel") * η0, h=a("h"),
               sa=a("srel0") * a("V"), drec=t[2] - t[1])
        return (; HG, t, par)
    end
end

# The series of each part in each channel, for one run
function channels(r)
    HG = r.HG
    t = r.t
    total = HG[9:12, :]
    parts = Dict(p => HG[ROWS[p], :] for p in PARTS)

    # the balance, every record
    sumparts = sum(parts[p] for p in PARTS)
    scale = maximum(abs, parts["arrangement"][[1, 4], :])
    balance = maximum(abs, total .- sumparts) / scale

    # the energy from eq. id3, per record
    PV = HG[41, :]
    ktr = parts["kinetic"][1, :] .+ parts["kinetic"][4, :]
    Erec = diff(ktr .+ 2 .* PV) ./ diff(t)
    E = mean(Erec)
    Espread = std(Erec) / abs(E)

    # the drift of the bulk moment, E t / 2, from the time of the first record
    t0 = t .- t[1]
    drift = E .* t0 ./ 2
    c = Dict{String,Dict{String,Vector{Float64}}}()
    c["xy"] = Dict(p => chan_xy(parts[p]) for p in PARTS)
    c["xy"]["total"] = chan_xy(total)
    c["normal"] = Dict(p => chan_nd(parts[p]) for p in PARTS)
    c["normal"]["total"] = chan_nd(total)
    # the bulk moment.  By eq. id3 the trace grows at (E/2 − Σ P V) in the drift and at
    # Σ_a P_a V_a (1 + Δ_a^ii/2) in the kicks; the Σ P V cancel exactly.  The parts:
    #   kinetic: tr G_kin/2 − E t/2 + ∫Σ P V (zero up to the step error),
    #   virial (in the place of the arrangement): (tr G_arr + tr G_fl)/2 − ∫Σ P V, which is
    #     ∫Σ_a P_a V_a Δ_a^ii/2, less its mean rate (Δ^ii has a mean: h is fixed);
    # the fluctuations, other and moves are carried in the virial or are zero.
    rate(y) = (y[end] - y[1]) / (t0[end])
    PVacc = PV .- PV[1]
    z = zeros(length(t))
    c["bulk"] = Dict(p => z for p in PARTS)
    c["bulk"]["kinetic"] = chan_tr(parts["kinetic"]) .- drift .+ PVacc
    vir = chan_tr(parts["arrangement"]) .+ chan_tr(parts["fluctuations"]) .+
          chan_tr(parts["other"]) .- PVacc
    vdrift = rate(vir)
    c["bulk"]["arrangement"] = vir .- vdrift .* t0
    c["bulk"]["total"] = chan_tr(total) .- drift .- vdrift .* t0

    # the drift beyond E t/2: the rate of the virial trace less Σ P V, i.e. ⟨Σ_a P_a V_a Δ_a^ii/2⟩,
    # over E/2
    extra = vdrift / (E / 2)

    # the boost charge K = G_E − t P, from the start of the record
    GE = HG[42:43, :] .+ HG[44:45, :]
    P = HG[7:8, :]
    K = GE .- t0' .* P
    return (; c, balance, E, Espread, K, extra)
end

# ⟨ΔA ΔB⟩ over the origins at lag l (records), with the drift of nothing removed
function cross(A, B, l)
    n = length(A) - l
    s = 0.0
    @inbounds for i in 1:n
        s += (A[i+l] - A[i]) * (B[i+l] - B[i])
    end
    return s / n
end

function analyse(lab, dir, io)
    fs = sort(filter(f -> endswith(f, ".h5"), readdir(dir; join=true)))
    R = [read_run(f) for f in fs]
    p = R[1].par
    tmic = p.h * sqrt(p.sa)
    Cs = [channels(r) for r in R]
    @printf(io, "# %s: %d runs, t_mic = %.4f\n", lab, length(R), tmic)
    @printf(io, "# balance: max |total − Σ parts| / max |arrangement trace| = %.1e (worst run)\n",
            maximum(c.balance for c in Cs))
    @printf(io, "# energy from id3: relative spread over the records %.1e (worst run)\n",
            maximum(c.Espread for c in Cs))
    ex = [c.extra for c in Cs]
    @printf(io, "# bulk: the drift beyond E t/2, <sum P V Delta^ii/2> / (E/2) = %+.5f(%.0f)\n",
            mean(ex), 1e5 * std(ex) / sqrt(length(ex)))

    # the Helfand curves on a grid of lags, per run
    nrec = minimum(length(r.t) for r in R)
    ls = unique(round.(Int, exp.(range(0, log(nrec ÷ 4); length=40))))
    keys5 = (PARTS..., "total")
    res = Dict{String,Any}()
    for ch in ("xy", "normal", "bulk")
        M = Dict{Tuple{String,String},Matrix{Float64}}()
        for (i, A) in enumerate(keys5), B in keys5[i:end]
            M[(A, B)] = [cross(c.c[ch][A], c.c[ch][B], l) / (2 * l * p.drec * p.norm0)
                         for l in ls, c in Cs]
        end
        res[ch] = M
    end
    τ = ls .* p.drec ./ tmic

    # the table at the lags of LAGS
    for ch in ("xy", "normal", "bulk")
        M = res[ch]
        @printf(io, "\n## %s, η_H in ν_0 (cross terms: 2⟨ΔAΔB⟩)\n", ch)
        @printf(io, "%-26s", "tau/t_mic")
        for L in LAGS
            @printf(io, "%14.2f", L)
        end
        println(io)
        rows = [(A, B) for (i, A) in enumerate(PARTS) for B in PARTS[i:end]]
        sumparts = zeros(length(ls), length(R))
        for (A, B) in rows
            f = A == B ? 1.0 : 2.0
            X = f .* M[(A, B)]
            sumparts .+= X
            maximum(abs, X) < 1e-12 && continue
            nm(x) = ch == "bulk" && x == "arrangement" ? "virial" : x
            @printf(io, "%-26s", A == B ? nm(A) : "$(nm(A)) x $(nm(B))")
            for L in LAGS
                j = argmin(abs.(τ .- L))
                @printf(io, "  %+.3f(%3.0f)", mean(X[j, :]),
                        1000 * std(X[j, :]) / sqrt(length(R)))
            end
            println(io)
        end
        for (nm, X) in (("sum of the parts", sumparts), ("total", M[("total", "total")]))
            @printf(io, "%-26s", nm)
            for L in LAGS
                j = argmin(abs.(τ .- L))
                @printf(io, "  %+.3f(%3.0f)", mean(X[j, :]), 1000 * std(X[j, :]) / sqrt(length(R)))
            end
            println(io)
        end
    end

    # the boost charge: ⟨ΔK²⟩ (both components) against the lag, in units of (A T_rel η0 t_mic)
    VK = [sum(cross(c.K[i, :], c.K[i, :], l) for i in 1:2) / 2 for l in ls, c in Cs]
    return (; τ, res, R, Cs, VK=VK ./ (p.norm0 * tmic), tmic, n=length(R))
end

function main()
    sets = [(split(a, "=")[1], split(a, "=")[2]) for a in ARGS]
    io = open(figpath(NAME * ".txt"), "w")
    out = [analyse(lab, dir, io) for (lab, dir) in sets]
    close(io)
    print(read(figpath(NAME * ".txt"), String))

    # the raw curves: the accumulated parts of the first run of the first set, three channels
    o = out[1]
    c = o.Cs[1]
    t = (o.R[1].t .- o.R[1].t[1]) ./ o.tmic
    fig, axs = subplots(1, 3; figsize=(13, 3.8))
    for (ax, ch) in zip(axs, ("xy", "normal", "bulk"))
        for (k, P) in enumerate((PARTS..., "total"))
            y = c.c[ch][P]
            maximum(abs, y) < 1e-9 * maximum(abs, c.c[ch]["total"]) && continue
            ax.plot(t, y .- y[1]; lw=P == "total" ? 1.6 : 0.9, color=P == "total" ? "k" : "C$(k - 1)",
                    label=P)
        end
        ax.set_title("$(sets[1][1]), one run: $ch", fontsize=10)
        ax.set_xlabel(L"t / t_{\rm mic}")
    end
    axs[1].set_ylabel("accumulated moment (code units)")
    axs[1].legend(fontsize=8)
    tight_layout()
    savefig(figpath(NAME * "_raw.png"); dpi=200)
    close(fig)

    # the Helfand curves: one row per set, columns xy, normal, bulk, and the boost charge
    fig, axs = subplots(length(out), 4; figsize=(16, 3.9 * length(out)), squeeze=false)
    for (r, o) in enumerate(out)
        for (col, ch) in enumerate(("xy", "normal", "bulk"))
            ax = axs[r, col]
            M = o.res[ch]
            m(X) = vec(mean(X; dims=2))
            e(X) = vec(std(X; dims=2)) ./ sqrt(o.n)
            for (k, P) in enumerate(PARTS)
                X = M[(P, P)]
                maximum(abs, X) < 1e-12 && continue
                lab = ch == "bulk" && P == "arrangement" ? "virial" : P
                ax.errorbar(o.τ, m(X), e(X); color="C$(k - 1)", lw=1, capsize=0, label=lab)
            end
            cr = sum(2 .* M[(A, B)] for (i, A) in enumerate(PARTS) for B in PARTS[i+1:end])
            ax.errorbar(o.τ, m(cr), e(cr); color="C7", ls="--", lw=1, capsize=0,
                        label="cross terms")
            T = M[("total", "total")]
            ax.errorbar(o.τ, m(T), e(T); color="k", lw=1.6, capsize=0, label="total")
            ax.axhline(0; color="k", lw=0.5)
            ax.set_xscale("log")
            ax.set_title("$(sets[r][1]): $ch", fontsize=10)
            ax.set_xlabel(L"\tau / t_{\rm mic}")
            col == 1 && ax.set_ylabel(L"\eta_H(\tau)/\eta_0")
            r == 1 && col == 1 && ax.legend(fontsize=8)
        end
        ax = axs[r, 4]
        ax.errorbar(o.τ, vec(mean(o.VK; dims=2)), vec(std(o.VK; dims=2)) ./ sqrt(o.n);
                    color="C0", capsize=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title("$(sets[r][1]): boost charge", fontsize=10)
        ax.set_xlabel(L"\tau / t_{\rm mic}")
        ax.set_ylabel(L"\langle \Delta K^2 \rangle / (A T_{\rm rel}\eta_0 t_{\rm mic})")
    end
    tight_layout()
    savefig(figpath(NAME * ".png"); dpi=200)
    println("wrote ", figpath(NAME * ".png"))
end

main()
