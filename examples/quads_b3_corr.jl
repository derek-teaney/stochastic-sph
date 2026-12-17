# quads_b3_corr.jl — stage B3 of docs/four_particle_boost.tex: the raw mode correlators the
# viscosities of quads_b3_modes.jl were read from, with the fits drawn on them.
#
# For each set (at rest and at v = 0.8) and the smallest k along x and along y, the projection
# on each exact mode of the (moving) fluid, |C(τ)/C(0)| on a log axis against τ/t_rel, where
# t_rel = 1/Γ_exact is the exact relaxation time of that mode: the data with its jackknife
# band, the fitted exponential e^{−Γτ} over its window (|C| > 0.25, as defaults_cross.jl), and
# the exact e^{−Γ_exact τ} (a straight line of slope −1 on these axes).  The end of the run is
# marked: a mode with Γ_exact t_run ≪ 1 cannot be read.
#
# Run:  julia --project=. examples/quads_b3_corr.jl ROOT_rest ROOT_v08 "rest_set=v_set=label;…"
#       writes quads_b3_corr.png in SR_FIGDIR
using PyPlot, StaticArrays, LinearAlgebra, Printf, Random, HDF5, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
include(joinpath(@__DIR__, "corr_lib.jl"))
include(joinpath(@__DIR__, "plotsetup.jl"))

const WCUT = 0.25
const MODES = (:shear, :sound_plus, :sound_minus)

slope(x, z) = (xm = mean_(x); sum((x .- xm) .* (z .- mean_(z))) / sum(abs2, x .- xm))

# the normalized projections of one set at the smallest k, for each direction and mode:
# the mean, the jackknife error of |C|, the fit and the exact rate
function curves(root, name, v)
    r = load_set(name, [name], v, "k", root; strict=false)
    out = Dict()
    for dir in (:par, :perp)
        c = r.C[(dir, 1)]
        kv = SVector{2}(c.k)
        m = bath_modes(r.Trel, v, r.etas, kv)
        B = m.beta
        X(C, a) = [transpose(B[:, a]) * C[:, :, i] * conj(B[:, a]) for i in axes(C, 3)]
        for mn in MODES
            a = mode_index(m, mn)
            y = X(c.C, a)
            y = y ./ y[1]
            n = length(c.Cs)
            tot = sum(c.Cs)
            ys = [abs.((P = X((tot - c.Cs[i]) / (n - 1), a); P ./ P[1])) for i in 1:n]
            ye = sqrt.((n - 1) / n .* sum(s -> abs2.(s .- abs.(y)), ys))
            iend = findfirst(i -> abs(y[i]) < WCUT, eachindex(y))
            it = 2:(iend === nothing ? length(y) : iend - 1)
            Γ = -slope(c.τ[it], log.(abs.(y[it])))
            out[(dir, mn)] = (τ=c.τ, y=abs.(y), ye, Γ, Γx=-imag(m.omega[a]), win=c.τ[last(it)],
                              kh=norm(kv) * r.h)
        end
    end
    return out
end

R0, RV = ARGS[1], ARGS[2]
cases = [split(c, "=") for c in split(ARGS[3], ";")]
mlab = Dict(:shear => "shear", :sound_plus => "sound +1", :sound_minus => "sound −1")
dlab = Dict(:par => "k along x", :perp => "k along y")

rows = [(dir, mn) for dir in (:par, :perp) for mn in MODES]
fig, axs = subplots(length(rows), 2 * length(cases); figsize=(4.0 * 2 * length(cases), 2.5 * length(rows)),
                    squeeze=false)
for (j, c) in enumerate(cases), (k, (root, set, v, tag)) in
                                 enumerate(((R0, c[1], 0.0, "rest"), (RV, c[2], 0.8, "v = 0.8")))
    cv = curves(root, set, v)
    col = 2(j - 1) + k
    for (i, key) in enumerate(rows)
        ax = axs[i, col]
        d = cv[key]
        x = d.τ .* d.Γx
        ax.fill_between(x, max.(d.y .- d.ye, 1e-3), d.y .+ d.ye; color="C0", alpha=0.25, lw=0)
        ax.plot(x, d.y; color="C0", lw=1, label="data")
        xs = range(0, maximum(x); length=50)
        ax.plot(xs, exp.(-(d.Γ / d.Γx) .* xs); color="C3", lw=1.2,
                label=@sprintf("fit, \$\\Gamma/\\Gamma_{\\rm ex}\$ = %.2f", d.Γ / d.Γx))
        ax.plot(xs, exp.(-xs); color="k", ls="--", lw=1, label="exact")
        ax.axvline(d.win * d.Γx; color="C3", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(0.05, 1.5)
        ax.legend(; fontsize=9, loc="lower left")
        ax.set_title(@sprintf("%s, %s: %s, %s, kh = %.2f", c[3], tag, mlab[key[2]], dlab[key[1]], d.kh);
                     fontsize=9)
        i == length(rows) && ax.set_xlabel("\$\\Gamma_{\\rm exact}\\,\\tau\$")
        col == 1 && ax.set_ylabel("\$|C(\\tau)/C(0)|\$")
    end
end
fig.tight_layout()
out = figpath(get(ENV, "QB_NAME", "quads_b3_corr") * ".png")
fig.savefig(out; dpi=150)
println("wrote ", out)
