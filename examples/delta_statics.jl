# delta_statics.jl — the statics of the departure Δ_a (docs/helfand_moments.tex, eq. Delta and
# "The departure and the number of neighbours"; item 4 of the owner's list, 2026-12-17).
#
# For one fluid (the settings of examples/equilibrium.jl: SR_H, SR_TRELH, SPH_KERNEL, …) and
# one h/a, the HMC start of nseeds seeds; on each configuration
#   M_a^ij = −V_a² Σ_b r_ab^i ∂^j W(r_ab),   Δ_a^ij = M_a^ij / V_a − δ^ij,
# and the three parts of the departure: the shear Δ^xy, the normal difference
# (Δ^xx − Δ^yy)/2 and the trace Δ^ii/2.  Prints, for each part,
#   the mean and the spread over the particles (δΔ = Δ less the mean of all configurations
#     for the trace; the shear and normal parts have mean zero by symmetry);
#   the variance of the sum per unit area, A⁻¹ ⟨(Σ_a V_a Δ_a)²⟩, in h² (the "⟨Δ²⟩h²" of the
#     note), and the same if the particles were independent, Σ_a V_a² ⟨Δ²⟩ / A;
#   the correlation ⟨Δ_a Δ_b⟩ / ⟨Δ²⟩ against r_ab / h, in bins of 0.25 h (written to a file).
#
#   julia -t 4 --project examples/delta_statics.jl L h/a nseeds tag
#
# The seeds are SR_SEED0 + 1, …, SR_SEED0 + nseeds.  Writes <tag>_s<first seed>_delta.txt
# (the summary) and <tag>_s<first seed>_delta_corr.txt (the correlations) in SR_OUTDIR
# (default the current directory).
#
# The variance of the sum from one configuration is one sample; the summary also gives it from
# the pair correlation, Σ_a V_a² ⟨δΔ²⟩ [1 + Σ_bins C(r) (pairs in the bin) · 2/N] / (A h²),
# which uses every pair.
using StaticArrays, LinearAlgebra, Printf, Statistics
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: setting, run_fluid, default_phys_dim, target_state, setup_fluid,
                 start_run!, particle_volumes!, update_thermodynamics!
using .StochSPH
const S = StochSPH

const L = parse(Float64, ARGS[1])
const HA = parse(Float64, ARGS[2])
const NSEEDS = parse(Int, ARGS[3])
const TAG = ARGS[4]
const OUT = abspath(setting("SR_OUTDIR", pwd()))
mkpath(OUT)

# The departure of every particle: (Δxy, (Δxx − Δyy)/2, Δii/2), and the volumes
function departures(ps, params, cl)
    nl = S.neighbor_list!(cl, ps, params.h)
    N = length(ps)
    D = zeros(N, 3)
    Threads.@threads for a in 1:N
        m = zero(SVector{4,Float64})
        for b in S.neighbors(nl, a)
            b == a && continue
            r = S.minimum_image(ps[a].x - ps[b].x, params.L)
            rm = norm(r)
            rm >= 2params.h && continue
            g = S.kernel_gradW(r, rm, params.h, params.kernel)
            m -= SVector(r[1] * g[1], r[1] * g[2], r[2] * g[1], r[2] * g[2])
        end
        Δ = ps[a].V * m - SVector(1.0, 0.0, 0.0, 1.0)      # M_a / V_a − 1
        D[a, 1] = (Δ[2] + Δ[3]) / 2
        D[a, 2] = (Δ[1] - Δ[4]) / 2
        D[a, 3] = (Δ[1] + Δ[4]) / 2
    end
    return D, [q.V for q in ps]
end

const NBIN = 16                                    # bins of 0.25 h out to 4 h
function correlations!(C, Cn, D, ps, params)
    N = length(ps)
    h = params.h
    for a in 1:N, b in (a + 1):N
        r = norm(S.minimum_image(ps[a].x - ps[b].x, params.L))
        k = floor(Int, r / (0.25h)) + 1
        k > NBIN && continue
        for p in 1:3
            C[k, p] += D[a, p] * D[b, p]
        end
        Cn[k] += 1
    end
    return nothing
end

function main()
    fl = run_fluid(; d=default_phys_dim(), h=setting("SR_H"), η_by_s=setting("SR_ETABYS", 0.2),
                   ζ_by_s=setting("SR_ZETABYS"))
    eos = fl.eos
    tgt = target_state(fl.srel0, 0.0, eos)
    hmc = (n=setting("SR_HMC_N"), tau=setting("SR_HMC_TAU"),
           dtfac=setting("SR_HMC_DTFAC", 0.35), taujit=setting("SR_HMC_TAUJIT", 0.5))

    confs = []
    nh2 = 0.0
    sa = 0.0
    seed0 = setting("SR_SEED0", 0)
    for seed in (seed0 + 1):(seed0 + NSEEDS)
        params, ps, cl, cold = setup_fluid(tgt, eos; h=setting("SR_H"), ha=HA, L, seed)
        start_run!(ps, params, cl, eos, tgt, cold, :hmc; seed, L, hmc, label="seed $seed")
        particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
        D, V = departures(ps, params, cl)
        push!(confs, (D=D, V=V, ps=deepcopy(ps), params=params))
        nh2 += length(ps) / (params.L[1] * params.L[2]) * params.h^2 / NSEEDS
        sa += mean(q.s for q in ps) / NSEEDS
        @printf("seed %d: N = %d, std Δxy = %.3e\n", seed, length(ps), std(D[:, 1]))
        flush(stdout)
    end

    # the mean over all configurations: zero for the shear and normal parts by symmetry (not
    # subtracted), and not zero for the trace (h is not expanded with the positions)
    mean_ = [mean(mean(c.D[:, p]) for c in confs) for p in 1:3]
    sub = [0.0, 0.0, mean_[3]]
    spread = zeros(3)
    sumvar = zeros(3)
    indep = zeros(3)
    C = zeros(NBIN, 3)
    Cn = zeros(NBIN)
    for c in confs
        A = c.params.L[1] * c.params.L[2]
        h = c.params.h
        D = c.D .- sub'
        for p in 1:3
            spread[p] += mean(D[:, p] .^ 2) / NSEEDS
            sumvar[p] += sum(c.V .* D[:, p])^2 / A / h^2 / NSEEDS
            indep[p] += sum(c.V .^ 2 .* D[:, p] .^ 2) / A / h^2 / NSEEDS
        end
        correlations!(C, Cn, D, c.ps, c.params)
    end

    kern = setting("SPH_KERNEL")
    names = ("shear Δxy", "normal (Δxx−Δyy)/2", "trace Δii/2")
    # the variance of the sum from the pair correlation (all pairs out to 4h)
    Npart = mean(length(c.ps) for c in confs)
    fromC = [indep[p] * (1 + sum(C[:, p]) / spread[p] / NSEEDS * 2 / Npart) for p in 1:3]

    name = "$(TAG)_s$(seed0 + 1)"
    open(joinpath(OUT, "$(name)_delta.txt"), "w") do io
        @printf(io, "# %s: kernel %s, h/a = %.2f, n h² = %.3f, s_a = %.2f, %d configurations\n",
                TAG, kern, HA, nh2, sa, NSEEDS)
        println(io, "# part  mean(Δ)  std(Δ)  A⁻¹⟨(Σ V δΔ)²⟩/h²  independent Σ V²δΔ²/(A h²)  ratio  from C(r)")
        for p in 1:3
            @printf(io, "%-22s %+.4e  %.4e  %.4e  %.4e  %.3f  %.4e\n", names[p], mean_[p],
                    sqrt(spread[p]), sumvar[p], indep[p], sumvar[p] / indep[p], fromC[p])
        end
    end
    open(joinpath(OUT, "$(name)_delta_corr.txt"), "w") do io
        println(io, "# r/h (bin centre)  ⟨Δ_a Δ_b⟩/⟨Δ²⟩ for the shear, normal, trace parts  pairs")
        for k in 1:NBIN
            Cn[k] == 0 && continue
            c = [C[k, p] / Cn[k] / spread[p] for p in 1:3]
            @printf(io, "%.3f  %+.4f  %+.4f  %+.4f  %d\n", (k - 0.5) * 0.25, c..., Cn[k])
        end
    end
    print(read(joinpath(OUT, "$(name)_delta.txt"), String))
end

main()
