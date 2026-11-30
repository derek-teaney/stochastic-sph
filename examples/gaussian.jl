# gaussian.jl — a Gaussian blob of energy at rest, evolved with deterministic hydrodynamics:
# the nonlinear expansion, with figures.  It replaces testgaussian.jl (examples/legacy).
#
# Run:  julia --project examples/gaussian.jl L h/a t_end [tag]
#   (-h, or too few arguments, prints this header)
#   L      the box (Lx = L, Ly ≈ L, snapped to the lattice)
#   h/a    the kernel scale over the lattice spacing (h from SR_H)
#   t_end  the length of the run
#   tag    the name of the outputs (default gaussian_d<d>)
#
# Outputs, in SR_OUTDIR (default: the current directory):
#   <tag>.toml            the run record: the inputs, the conservation of H, the entropy
#                         produced
#   <tag>_slice.toml      e and M_x along x at y = Ly/2, at the start and at the end (the
#                         kernel averages of plot_slice): the data of the figures, and the
#                         physics test's comparison with its reference (test/physics/gaussian.jl)
#   <tag>_ic.png          the particles colored by e, and e along x, at the start
#   <tag>_evolution.png   e along x at several times
#   <tag>_final.png       as _ic, at the end
# The figures need PyPlot (the full project); SR_PLOT=0 turns them off.
#
# The blob: e(x, y) = δ + A exp(−Δx²/2σx² − Δy²/2σy²) about the center of the box, summed
# over the periodic images ±1 in each direction, at rest; the entropy density is
# s_rel(e).  A = 1, δ = 0.1, σx = 0.1, σy = 0.14 (the constants below).
#
# The inputs (src/settings.jl, `julia src/settings.jl --list`):
#   SR_H         the kernel scale h (default 0.05)
#   SR_ETAHAT    η̂ (default 0.002/c_s: η/s = c_s η̂ = 0.002), SR_ZETAHAT ζ̂ (default 0)
#   SR_EOS_SIGMA σ of the EOS, s = σ T^d (default 1; 3/2 at d = 2 is the fluid before the
#                units, T_rel = e^{1/3}, docs/units_plan.tex)
#   SR_CS2       c_s² (default 0: the conformal fluid of dimension d, 1/d)
#   SR_PHYS_DIM  d = 2 (default) or 3
#   SR_OUTDIR, SR_PLOT
#
# Deterministic mode (SPH_MODE=deterministic): the tree-level Hamiltonian.
get(ENV, "SPH_MODE", "deterministic") == "deterministic" ||
    error("gaussian.jl is deterministic: unset SPH_MODE (it is $(ENV["SPH_MODE"]))")
ENV["SPH_MODE"] = "deterministic"

const NARGS = 3                          # the required arguments

# -h, --help, or too few arguments: this header, then stop (before the library loads)
if any(a -> a in ("-h", "--help"), ARGS) || length(ARGS) < NARGS
    for line in eachline(@__FILE__)
        startswith(line, "#") || break
        println(replace(line, r"^# ?" => ""))
    end
    exit(any(a -> a in ("-h", "--help"), ARGS) ? 0 : 1)
end

using Printf, LinearAlgebra, StaticArrays, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH

# the blob
const AMP = 1.0          # A, the amplitude of e
const FLOOR = 0.1        # δ, the energy density far from the blob
const SIGMA_X = 0.1
const SIGMA_Y = 0.14

# ── The inputs ───────────────────────────────────────────────────────────────
function read_inputs(argv)
    length(argv) >= 3 || error("usage: julia --project examples/gaussian.jl L h/a t_end [tag]")

    d = setting("SR_PHYS_DIM")
    args = (L=parse(Float64, argv[1]), ha=parse(Float64, argv[2]),
            t_end=parse(Float64, argv[3]), argv=collect(argv))
    tag = length(argv) > 3 ? argv[4] : "gaussian_d$(d)"

    cs2 = setting("SR_CS2", 0.0)
    cs = sqrt(cs2 > 0 ? cs2 : 1 / d)
    etahat = setting("SR_ETAHAT", 0.002 / cs)
    zetahat = setting("SR_ZETAHAT")
    physics = (d=d, etahat=etahat, zetahat=zetahat, etas=cs * etahat, zetas=cs * zetahat,
               cs2=cs2, sigma=setting("SR_EOS_SIGMA"), h=setting("SR_H"), A=AMP, floor=FLOOR,
               sigma_x=SIGMA_X, sigma_y=SIGMA_Y)
    output = (outdir=setting("SR_OUTDIR", pwd()), plot=setting("SR_PLOT"), tag=tag)
    return (; args, physics, output)
end

const CFG = read_inputs(ARGS)
for g in (:args, :physics, :output)
    t = getfield(CFG, g)
    items = ["$k = $v" for (k, v) in pairs(t) if k !== :argv]
    println(rpad("config $g:", 18), join(items, ", "))
end

# PyPlot first, so that a missing PyPlot stops the run before it starts
CFG.output.plot && include(joinpath(@__DIR__, "plotsetup.jl"))

# ── The fluid ────────────────────────────────────────────────────────────────
const A = CFG.args
const P = CFG.physics
cs2v = P.cs2 > 0 ? P.cs2 : 1 / P.d
# s = σ T^d; off conformal the scale is at T = 1 (Λ = 1, s_Λ = σ)
eos = cs2v == 1 / P.d ? conformal_eos(P.d; σ=P.sigma, η_by_s=P.etas, ζ_by_s=P.zetas) :
      constant_cs2_eos(; d=P.d, cs2=cs2v, σ=P.sigma, s_Λ=P.sigma, η_by_s=P.etas,
                       ζ_by_s=P.zetas)

# the box of the run (the lattice snaps Ly), for the center and the images
box = redirect_stdout(() -> SimParams(A.L, A.L, P.h, A.ha; phys_dim=P.d), devnull).L

# e(x, y): the floor and the blob with its periodic images
function energy_density(x, y)
    e = P.floor
    for mx in -1:1, my in -1:1
        dx = x - (box[1] / 2 + mx * box[1])
        dy = y - (box[2] / 2 + my * box[2])
        e += P.A * exp(-dx^2 / (2 * P.sigma_x^2) - dy^2 / (2 * P.sigma_y^2))
    end
    return e
end

params, ps, cl, eos = setup_ic(P.h, A.ha, eos, (x, y) -> srel(eos, energy_density(x, y)),
                               (x, y) -> SVector(0.0, 0.0); L=A.L, phys_dim=P.d)
@printf("c_s² = %.4g  η/s = %.4g  ζ/s = %.4g  d = %d  N = %d\n", cs2v, P.etas, P.zetas,
        P.d, params.N)

# e and M_x along x at y = Ly/2 (the kernel averages)
function slice(t)
    xs, es = plot_slice(ps, params, cl; field=p -> p.e, dim=:x)
    _, Mx = plot_slice(ps, params, cl; field=p -> p.M[1], dim=:x)
    return (; t, xs=collect(xs), es, Mx)
end

# the particles colored by e, and e along x
function state_figure(s, title, file)
    fig, (ax1, ax2) = subplots(1, 2; figsize=(11, 4.5))
    fig.suptitle(title)
    plot_particles(ps, params; field=p -> p.e, clabel="e", title="e", ax=ax1)
    ax2.plot(s.xs, s.es)
    ax2.set_xlabel("x")
    ax2.set_ylabel("e at y = Ly/2")
    tight_layout()
    savefig(file; dpi=150)
end

mkpath(CFG.output.outdir)
base = joinpath(CFG.output.outdir, CFG.output.tag)
title = @sprintf("Gaussian  A=%g  σ=(%g, %g)  d=%d  c_s²=%.3g  η/s=%.3g  ζ/s=%.3g", P.A,
                 P.sigma_x, P.sigma_y, P.d, cs2v, P.etas, P.zetas)
s_start = slice(0.0)
CFG.output.plot && state_figure(s_start, "start: " * title, base * "_ic.png")

# ── The run ──────────────────────────────────────────────────────────────────
# the deterministic step (generic_step!: viscous half steps around the leapfrog), with the
# time step of compute_dt, the last one shortened to end at t_end
H0 = sum(p.H for p in ps)
S0 = sum(entropy_of(p) for p in ps)
dotm = zeros(SVector{2,Float64}, params.N)

# a line of the table, and a slice for the figures, about every 12% of t_end
every = A.t_end / 8
next_mark = every
slices = CFG.output.plot ? [s_start] : []
@printf("  %8s  %10s  %10s  %12s  %12s\n", "step", "t", "dt", "ΔH/H₀", "ΔS/S₀")

t = 0.0
step = 0
wall0 = time()
while t < A.t_end
    global t, step, next_mark
    dt = compute_dt(ps, params, eos; mode=:viscous)
    dt = min(dt, A.t_end - t)
    generic_step!(ps, params, cl, dt, t, eos, dotm)
    t += dt
    step += 1

    if t >= next_mark - 1e-12 || t >= A.t_end
        H = sum(p.H for p in ps)
        S = sum(entropy_of(p) for p in ps)
        @printf("  %8d  %10.4f  %10.3e  %+12.3e  %+12.3e\n", step, t, dt, (H - H0) / abs(H0),
                (S - S0) / S0)
        CFG.output.plot && push!(slices, slice(t))
        next_mark += every
    end
end
wall = time() - wall0

H1 = sum(p.H for p in ps)
S1 = sum(entropy_of(p) for p in ps)
dH = (H1 - H0) / abs(H0)
dS = (S1 - S0) / S0
@printf("%d steps to t = %.4g, %.1f s\n", step, t, wall)
@printf("conservation:  ΔH/H = %+.2e  ΔS/S = %+.2e (the entropy produced)\n", dH, dS)

# ── The records ──────────────────────────────────────────────────────────────
s_end = slice(t)
write_record(base;
             run=(driver="gaussian.jl", tag=CFG.output.tag, args=A.argv),
             config=(args=A, physics=P, output=CFG.output),
             params, eos,
             driver=(N=params.N, cs2=cs2v, steps=step, t_end=t),
             outcome=(dH=dH, dS=dS, wall_s=wall))

# the slices: x, then e and M_x at the start and at the end
open(base * "_slice.toml", "w") do io
    TOML.print(io,
               Dict("about" => "examples/gaussian.jl: e and M_x along x at y = Ly/2 (plot_slice)",
                    "args" => Dict("L" => A.L, "ha" => A.ha, "t_end" => A.t_end),
                    "physics" => Dict(string(k) => v for (k, v) in pairs(P)),
                    "N" => params.N, "steps" => step, "x" => s_end.xs,
                    "e_start" => s_start.es, "e" => s_end.es, "Mx" => s_end.Mx))
end
println("wrote $base.toml, $(base)_slice.toml")

# ── The figures ──────────────────────────────────────────────────────────────
if CFG.output.plot
    _, ax = subplots(1, 1; figsize=(9, 5))
    cmap = get_cmap("plasma")
    for (i, s) in enumerate(slices)
        color = cmap(0.05 + 0.85 * (i - 1) / max(length(slices) - 1, 1))
        ax.plot(s.xs, s.es; color=color, label=@sprintf("t = %.3g", s.t))
    end
    ax.set_xlabel("x")
    ax.set_ylabel("e at y = Ly/2")
    ax.set_title(title)
    ax.legend(; fontsize=7, ncol=2)
    tight_layout()
    savefig(base * "_evolution.png"; dpi=150)

    state_figure(s_end, @sprintf("end, t = %.3g: %s", t, title), base * "_final.png")
    println("wrote the figures $(base)_{ic,evolution,final}.png")
end
