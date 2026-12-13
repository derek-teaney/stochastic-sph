# eres_e0_plots.jl — the figures of stage E0 (docs/energy_residual.tex): the checks of
# test/testenergyresidual.jl drawn as scatter plots, and the dispersion of the step on the
# lattice.
#
# Run:  SR_FIGDIR=<dir> julia --project=. examples/eres_e0_plots.jl
ENV["SPH_RENORM"] = get(ENV, "SPH_RENORM", "0")
using StaticArrays, LinearAlgebra, Random, Printf
include(joinpath(@__DIR__, "eres_dispersion.jl"))
include(joinpath(@__DIR__, "plotsetup.jl"))
using .StochSPH
using .StochSPH: minimum_image

rng = Xoshiro(3)
eos = conformal_eos(2; η_by_s=0.5)
params, ps, cl, eos = setup_ic(5.0, 3.0, eos, (x, y) -> 1.0 + 0.3 * sin(0.7x) * cos(0.4y),
                               (x, y) -> SVector(0.2 + 0.1 * sin(0.3y), 0.1 * cos(0.5x));
                               L=90.0, lattice=:hex, phys_dim=2, jitter=0.3)
particle_volumes!(ps, params, cl)
update_thermodynamics!(ps, eos)
const γE = 2.0
const dt = 0.002
N = params.N
stars = StochSPH.eres_stars(ps, params, cl, eos, γE, params.h)

fig, axs = subplots(1, 3; figsize=(14, 4.3))

# (a) the covariance of the conditioned transfers, one star
st = stars[17]
n = length(st.b)
X = hcat([collect(r) for r in st.r]...)'
Kd = Diagonal(st.κ)
Cth = 2dt * (Kd - Kd * X * inv(X' * Kd * X) * X' * Kd)
C = zeros(n, n)
ns = 200_000
for _ in 1:ns
    𝓔 = StochSPH.eres_condition(sqrt.(2dt .* st.κ) .* randn(rng, n), st.r, st.κ)
    C .+= 𝓔 * 𝓔'
end
C ./= ns
sc = maximum(abs.(Cth))
axs[1].plot(vec(Cth) ./ sc, vec(C) ./ sc, "."; ms=1.5)
axs[1].plot([-0.3, 1.05], [-0.3, 1.05], "k-"; lw=0.5)
axs[1].set_xlabel("conditional covariance, theory / max")
axs[1].set_ylabel("sample covariance / max")
axs[1].set_title(@sprintf("(a) covariance, star of %d, %d draws", n, ns))
@printf("(a) max |C − C_th| / max C_th = %.4f\n", maximum(abs.(C - Cth)) / sc)

# (b) the Hastings ratio: eq. elnq against the densities on the allowed subspace
function lndens(𝓔, κ, X, dt)
    Kd = Diagonal(κ)
    Cc = 2dt * (Kd - Kd * X * inv(X' * Kd * X) * X' * Kd)
    Q = nullspace(Matrix(X'))
    Cz = Symmetric(Q' * Cc * Q)
    z = Q' * 𝓔
    return -0.5 * dot(z, Cz \ z) - 0.5 * logdet(Cz) - 0.5 * length(z) * log(2π)
end
for (case, col) in (("state", "C0"), ("general", "C3"))
    local xs, ys
    xs = Float64[]
    ys = Float64[]
    for trial in 1:100
        a = rand(rng, 1:N)
        # the bonds with κ above 1e-4 of the largest: with all of them (κ over ten decades)
        # the direct density is not computable in double precision
        s0 = stars[a]
        keep = s0.κ .> 1e-4 * maximum(s0.κ)
        st = StochSPH.EnergyStar(a, s0.b[keep], s0.r[keep], s0.κ[keep])
        n = length(st.b)
        X = hcat([collect(r) for r in st.r]...)'
        κm = sum(st.κ) / n
        κ = case == "state" ? st.κ : κm .* (0.5 .+ 1.5 .* rand(rng, n))
        𝓔 = StochSPH.eres_condition(sqrt.(2dt .* κ) .* randn(rng, n), st.r, κ)
        if case == "state"
            pa = ps[a]
            r = StochSPH.eres_curvature(pa.H - sum(𝓔), pa.m, pa.V, eos) /
                StochSPH.eres_curvature(pa.H, pa.m, pa.V, eos)
            κ′ = κ .* r
        else
            κ′ = κm .* (0.5 .+ 1.5 .* rand(rng, n))
        end
        push!(xs, lndens(-𝓔, κ′, X, dt) - lndens(𝓔, κ, X, dt))
        push!(ys, StochSPH.eres_lnq(𝓔, st.r, κ, κ′, dt))
    end
    axs[2].plot(xs, ys, "o"; ms=3, color=col, mfc="none",
                label=case == "state" ? "κ′ of the new state (100 stars)" :
                      "κ, κ′ random per bond (100 stars)")
    @printf("(b) %s: max |elnq − direct| = %.1e over %d draws, range of ln q'/q %.1f to %.1f\n",
            case, maximum(abs, ys .- xs), length(xs), minimum(xs), maximum(xs))
end
lo, hi = axs[2].get_xlim()
axs[2].plot([lo, hi], [lo, hi], "k-"; lw=0.5)
axs[2].set_xlabel("ln(q′/q), from the densities on the subspace")
axs[2].set_ylabel("ln(q′/q), eq. elnq")
axs[2].set_title("(b) the Hastings factor")
axs[2].legend(; fontsize=8)

# (c) the derivative against a central difference of K_E
β = [1 / p.T for p in ps] .* (1 .+ 0.01 .* randn(rng, N))
g = StochSPH.eres_grad(stars, β, N)
cs = rand(rng, 1:N, 60)
fd = Float64[]
for c in cs
    ε = 1e-4 * β[c]
    bp = copy(β)
    bp[c] += ε
    bm = copy(β)
    bm[c] -= ε
    push!(fd, (StochSPH.eres_K(stars, bp) - StochSPH.eres_K(stars, bm)) / (2ε))
end
axs[3].plot(fd, g[cs], "o"; ms=3, mfc="none")
lo, hi = extrema(fd)
axs[3].plot([lo, hi], [lo, hi], "k-"; lw=0.5)
axs[3].set_xlabel("central difference of K_E")
axs[3].set_ylabel("eq. estep, ∂K_E/∂β⁰")
axs[3].set_title("(c) the step is the derivative (60 particles)")
@printf("(c) max relative difference = %.1e\n", maximum(abs.(fd .- g[cs]) ./ abs.(g[cs])))
fig.tight_layout()
fig.savefig(figpath("eres_e0.png"))

# the dispersion on the lattice
fig, axs = subplots(1, 2; figsize=(11, 4.3))
kk = 10 .^ range(-1.3, log10(3.5); length=200)
for (ha, ls) in ((3.0, "-"), (2.0, "--")), (he, col) in ((1.0, "C0"), (0.5, "C3"))
    rs, ws, latt = eres_lattice_star(ha, he)
    gx = [eres_gamma(SVector(k / he, 0.0), rs, ws) for k in kk]
    gy = [eres_gamma(SVector(0.0, k / he), rs, ws) for k in kk]
    axs[1].loglog(kk, gx, ls; color=col, label="h/a = $(Int(ha)), h_e/h = $he, k along x")
    ha == 3 && axs[1].loglog(kk, gy, ":"; color=col, label="h/a = 3, h_e/h = $he, k along y")
    ha == 3 && axs[2].plot(kk ./ 1, gx ./ (eres_c4(rs, ws, he)[1] .* kk .^ 4), ls; color=col,
                           label="h/a = 3, h_e/h = $he")
end
c4c = eres_c4_continuum()
axs[1].loglog(kk, c4c .* kk .^ 4, "k-"; lw=0.6, label=@sprintf("continuum, %.4f (k h_e)⁴", c4c))
axs[1].set_ylim(1e-6, 5)
axs[1].set_xlabel("k h_e")
axs[1].set_ylabel("Γ(k) / γ_E")
axs[1].set_title("(a) the rate of a plane wave of β⁰")
axs[1].legend(; fontsize=8)
axs[2].set_xscale("log")
axs[2].set_xlabel("k h_e")
axs[2].set_ylabel("Γ(k) / (γ_E c₄ (k h_e)⁴)")
axs[2].set_title("(b) the departure from k⁴, k along x")
axs[2].legend(; fontsize=8)
fig.tight_layout()
fig.savefig(figpath("eres_dispersion.png"))
println("figures in ", figpath(""))
