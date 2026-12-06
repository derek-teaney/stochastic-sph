using StaticArrays
using Random
using LinearAlgebra
using Printf

abstract type AbstractKernel end
struct WendlandC2_2D <: AbstractKernel end   # sim dimension = 2 (default)
struct WendlandC4_2D <: AbstractKernel end   # 2D, smoother (SPH_KERNEL=wc4); same support 2h
struct WendlandC6_2D <: AbstractKernel end   # 2D, smoother still (SPH_KERNEL=wc6); same support 2h

# The kernel type is a parameter, so that every function taking params is compiled for one
# concrete kernel.
#
# With the field typed AbstractKernel and four kernel methods, Julia stops union-splitting:
# each kernel call in the neighbour loops becomes a dynamic dispatch with an allocation (5×
# slower, and worse with several realizations in one process).
mutable struct SimParams{K<:AbstractKernel,G<:AbstractGravity}
    L::SVector{2,Float64}  # (Lx, Ly) after snapping to lattice
    a::Float64             # lattice constant (= h/ha_ratio); uniform in x and y
    h::Float64             # smoothing length
    N::Int                 # total particle count
    vol::Float64           # area per particle
    seed::Int
    phys_dim::Int          # physical dimension d, 2 or 3 (dimension.tex)
    lattice::Symbol        # :hex, the only lattice
    kernel::K              # WendlandC2_2D(), C4, C6 (SPH_KERNEL)
    gravity::G             # the background (gravity.jl); NoGravity() is flat space
end

# The scheme (docs/focus_plan.tex; removed options: tag pre-prune).
#
# The simulation is 2D.
#
# The Hamiltonian is the n-scheme, H = Σ_a e_a(s_a, m_a, V_a) with V_a = 1/n_a
# (volume_n.tex, energystep.tex; ideal.jl).
#
# The ideal step is the generalized leapfrog (ideal.jl, leapfrog_step!; hmc.jl).
#
# The viscous step is the inverse-moment step (inverse_moment.tex; viscous.jl,
# stochastic.jl), with the Hastings correction of the stochastic step (SPH_HASTINGS,
# StochOptions).
#
# The measure of the stochastic step and of hybrid Monte Carlo is the Liouville measure
# (equilibrium_positions.tex, Appendix A): flat in the entropy, the measure the Hamiltonian
# ideal step preserves (s_a the adiabatic invariant).
#
# The votes, the heat bath and the equilibrium start weight a state by S_a − ln T_a.

# The largest Lorentz factor a fluid particle may have (docs/inverse_moment.tex, Stage 2
# results).
#
# A state with γ > SPH_GAMMA_MAX has no weight: the stochastic votes, the equilibrium start
# and hybrid Monte Carlo reject it, through particle_entropy.  The comoving structures are
# built with the velocity capped there.
#
# Why: near the light cone the inversion of the equation of state loses accuracy as
# 1e-16 γ² (relative, in 1 − v², T, S), and the comoving metric and the residual
# coefficients become singular; nothing in our flows needs γ ≳ 10.
#
# Default 100 (|v|² ≤ 1 − 10⁻⁴).
const GAMMA_MAX = setting("SPH_GAMMA_MAX")

# The mode, SPH_MODE: stochastic (the default) or deterministic.
#
# Deterministic hydrodynamics has no fluctuations, so no counterterms: the tree-level
# Hamiltonian (SPH_RENORM=0), and the stochastic step stops (check_stochastic_dims).
#
# A deterministic script (sound.jl, gaussian.jl) puts SPH_MODE=deterministic in the
# environment before it loads the library.
const DETERMINISTIC = setting("SPH_MODE") === :deterministic

# deterministic: SPH_RENORM unset or 0; anything else is a mix nobody intends
let r = setting_peek("SPH_RENORM")
    if DETERMINISTIC && r !== nothing && !(lowercase(strip(r)) in ("0", "false"))
        error("SPH_MODE=deterministic with SPH_RENORM=$r: deterministic runs are at the tree level.  " *
              "Unset SPH_RENORM (or set it to 0).")
    end
end

# The renormalization, SPH_RENORM: split (the default, SPH_RENORM unset), sscheme,
# or 0 (the tree level).  Deterministic mode: always the tree level.
#
# SPH_RENORM=split (docs/step5_plan.tex, docs/renormalization_review.tex): Step 5, the
# label part of the counterterm in the measure, the rest in H (renorm_split.jl).
#
# It supports d = 2 only (check_split).
const SPLIT = let r = setting_peek("SPH_RENORM")
    !DETERMINISTIC && (r === nothing || lowercase(strip(r)) == "split")
end

# SPH_RENORM=sscheme (docs/renorm3.tex, docs/sscheme_plan.tex): state counting at one loop,
# s = S_t − Δ_χ − Δ_ℓ (sscheme.jl).
#
# The particle carries the label pa.s (which can be ≤ 0) and its target entropy pa.St; the
# volume, energy and velocity are stored (pa.V, pa.H, pa.v), not derived from s.
#
# Same requirements as split (check_sscheme).
const SSCHEME = let r = setting_peek("SPH_RENORM")
    r !== nothing && lowercase(strip(r)) == "sscheme"
end

# the Hamiltonian has a domain (split, sscheme): a state outside it has NaN fields,
# and hybrid Monte Carlo rejects the trajectory
const HAS_DOMAIN = SPLIT || SSCHEME

# the values of SPH_RENORM; any other stops here
let r = setting_peek("SPH_RENORM")
    r === nothing || lowercase(strip(r)) in ("split", "sscheme", "0", "false") ||
        error("SPH_RENORM=$r: the values are split (the default), sscheme and 0 (the tree level).  SPH_RENORM=1 (the entropy shift, not " *
              "consistent with one loop) and SPH_RENORM=legendre were removed on 2026-11-26; to rerun an old line use commit 9846a6c " *
              "(docs/sscheme_plan.tex, sec:prune).")
end

const V2MAX = 1 - 1 / GAMMA_MAX^2

# the velocity with |v|² capped at V2MAX (the same vector, unchanged, below the cap)
function cap_velocity(v::SVector{2,Float64})
    v2 = dot(v, v)
    return v2 <= V2MAX ? v : v * sqrt(V2MAX / v2)
end

# Primary constructor: fixes a = h/ha_ratio, then snaps Lx and Ly to the nearest integer
# multiples of the hex lattice spacings (a in x, a√3/2 in y).
function SimParams(Lx_t::Real, Ly_t::Real, h, ha_ratio; seed=42,
                   phys_dim=default_phys_dim(), lattice=:hex,
                   gravity::AbstractGravity=NoGravity())
    a = h / ha_ratio
    lattice === :hex ||
        error("SimParams: lattice = :$lattice; the hexagonal lattice is the only one (the square lattice was removed on " *
              "2026-11-27, docs/focus_plan.tex Q8; tag pre-prune)")
    begin
        dy = a * sqrt(3) / 2
        Nx = round(Int, Lx_t / a)
        Ny = 2 * round(Int, Ly_t / (2*dy))   # force even for periodic offset rows
        Lx = Nx * a
        Ly = Ny * dy
        N = Nx * Ny
        vol = a^2 * sqrt(3) / 2
        kernels = Dict("wc2" => WendlandC2_2D(), "wc4" => WendlandC4_2D(),
                       "wc6" => WendlandC6_2D())
        kernel = kernels[setting("SPH_KERNEL")]
    end

    L = SVector(Lx, Ly)
    dim_str = kernel isa WendlandC4_2D ? "2D (Wendland C4)" :
              kernel isa WendlandC6_2D ? "2D (Wendland C6)" : "2D"
    @printf("SimParams: Lx=%-6g  Ly=%-6g  a=%-8g  h=%-8g  N=%-6d  h/a=%.3g  vol=%.4g  lattice=%s  sim=%s  dissipation=%s\n",
            Lx, Ly, a, h, N, h/a, vol, lattice, dim_str, "moment")
    h/a < 0.5 &&
        @warn "h/a = $(h/a) < 0.5: particles barely overlap, shot noise will dominate"
    h/a > 10 && @warn "h/a = $(h/a) > 10: very diffuse smoothing, resolution is poor"
    @printf("SimParams: dissipation = moment, inverse-moment faces and the conditioned residual (inverse_moment.tex)\n")
    @printf("SimParams: hamiltonian = energy (energystep.tex)\n")
    @printf("SimParams: volume = number, V_a = 1/n_a (volume_n.tex)\n")
    @printf("SimParams: ideal = generalized, the generalized leapfrog (hmc.jl)\n")
    @printf("SimParams: measure = liouville, flat in the entropy (S_a − ln T_a in the votes)\n")
    if !(gravity isa NoGravity)
        check_gravity(gravity)
        @printf("SimParams: gravity = %s (gravity.jl)\n", describe(gravity))
    end
    if DETERMINISTIC
        @printf("SimParams: mode = deterministic, the tree-level Hamiltonian (no counterterms), phys_dim = %d\n",
                phys_dim)
    end

    sp = SimParams(L, a, h, N, vol, seed, phys_dim, lattice, kernel, gravity)
    check_split(sp)                               # split: checks; sets V̄ before any map is used
    check_sscheme(sp)                             # sscheme: checks (sscheme.jl)
    sp
end

# Stochastic runs (the stochastic step, hybrid Monte Carlo) are two-dimensional
# (dimension.tex).
function check_stochastic_dims(params::SimParams)
    DETERMINISTIC &&
        error("SPH_MODE=deterministic: the stochastic step and hybrid Monte Carlo need the stochastic mode (the default)")
    check_split(params)                          # SPH_RENORM=split (renorm_split.jl)
    check_sscheme(params)                         # SPH_RENORM=sscheme (sscheme.jl)
    params.gravity isa NoGravity ||
        error("gravity: the stochastic step and hybrid Monte Carlo in a background are stage E, not implemented")
    params.phys_dim == 2 ||
        error("stochastic runs need phys_dim = sim_dim (= 2), got phys_dim = $(params.phys_dim): with fluctuations the fluid is the " *
              "one the particles span (dimension.tex); phys_dim ≠ sim_dim is for deterministic runs only")
    return nothing
end

# The default physical dimension of a run (dimension.tex): d = d_s = 2.
#
# A deterministic run may ask for phys_dim = 3 (a z-independent 3D fluid, cs² = 1/3,
# ζ_eff = ζ + η/3).
default_phys_dim() = 2

# Square-box convenience wrapper: SimParams(L, h, ha_ratio; kw...) → Lx=Ly=L.
SimParams(L::Real, h, ha_ratio; kw...) = SimParams(L, L, h, ha_ratio; kw...)

# The simulation dimension d_s: the number of directions the particles span, always 2.
sim_dim(params::SimParams) = 2

# ── Equation of state ─────────────────────────────────────────────────────────

abstract type AbstractEOS end

# The equation of state with a constant speed of sound (dimension.tex; docs/units_plan.tex,
# "The equation of state in the code"), at the rest-frame temperature T:
#   p = A T^n,   n = 1 + 1/cs²,   e = p/cs²,   s = dp/dT = σ T^d (T/Λ)^x,   x = 1/cs² − d.
#
# Thermodynamically consistent (ds/de = 1/T, dp/dT = s) for any cs²; conformal for cs² = 1/d
# (x = 0, no scale Λ).
#
# The units: s = σ T^d, σ = 1 by default, so ℓ_Q = s^(−1/d) and T are 1 together.
#
# Built with conformal_eos and constant_cs2_eos, which take what a person thinks about (d,
# cs², σ, the scale Λ or as an entropy density s_Λ = σ Λ^d, η/s, ζ/s) and derive A and
# T_scale.  The inputs of a run: run_fluid (docs/inputs_plan.tex).
struct ConstantCs2EOS <: AbstractEOS
    d       :: Int        # the physical dimension
    cs2_val :: Float64    # the speed of sound squared
    σ       :: Float64    # the entropy constant, s = σ T^d (T/Λ)^x
    sΛ      :: Float64    # the scale as an entropy density, σ Λ^d (NaN: conformal)
    Λ       :: Float64    # the scale, (s_Λ/σ)^(1/d) (NaN: conformal)
    A       :: Float64    # p = A T^n
    T_scale :: Float64    # T = T_scale e^(cs²/(1 + cs²)), from A
    ηs      :: Float64    # η/s, the shear viscosity (eta_by_s)
    ζs      :: Float64    # ζ/s, the bulk viscosity (zeta_by_s)
end

# T_scale from A: e = (T/T_scale)^n, so p = cs² T_scale^(−n) T^n and T_scale = (cs²/A)^(1/n).
function eos_from_A(d, cs2, σ, sΛ, Λ, A; η_by_s, ζ_by_s)
    n = 1 + 1 / cs2
    T_scale = (cs2 / A)^(1 / n)
    return ConstantCs2EOS(d, cs2, σ, sΛ, Λ, A, T_scale, Float64(η_by_s), Float64(ζ_by_s))
end

# The conformal fluid in d dimensions: cs² = 1/d, s = σ T^d, no scale.  Production:
# conformal_eos(2), s = T² (ℓ_Q = T_0 = 1).
function conformal_eos(d::Integer; σ=1.0, η_by_s=0.0, ζ_by_s=0.0)
    cs2 = 1.0 / d
    A = σ / (1 + d)
    return eos_from_A(d, cs2, σ, NaN, NaN, A; η_by_s, ζ_by_s)
end

# A fluid of constant cs² in d dimensions: s = σ T^d (T/Λ)^x.  The scale is required (a
# non-conformal fluid has one), given either as Λ, the temperature, or as the entropy
# density there, s_Λ = σ Λ^d.
#
# A = σ Λ^(−x)/n.  (cs² = 1/d gives the conformal fluid, x = 0, whatever the scale.)
function constant_cs2_eos(; d::Integer, cs2, σ=1.0, s_Λ=nothing, Λ=nothing, η_by_s=0.0,
                          ζ_by_s=0.0)
    if (s_Λ === nothing) == (Λ === nothing)
        error("constant_cs2_eos: give the scale as s_Λ or as Λ, one of them")
    end
    if Λ === nothing
        s_Λ > 0 || error("constant_cs2_eos: the scale s_Λ must be positive (got $s_Λ)")
        Λ = (s_Λ / σ)^(1 / d)
    else
        Λ > 0 || error("constant_cs2_eos: the scale Λ must be positive (got $Λ)")
        s_Λ = σ * Λ^d
    end

    n = 1 + 1 / cs2
    x = 1 / cs2 - d
    A = σ * Λ^(-x) / n
    return eos_from_A(d, cs2, σ, s_Λ, Λ, A; η_by_s, ζ_by_s)
end

# The fluid of a run from its settings (docs/inputs_plan.tex, "The inputs"): σ
# (SR_EOS_SIGMA), the temperature as exactly one of SR_TRELH = T_rel,0 h and
# SR_SREL0HD = s_rel,0 h^d (neither: s_rel,0 h^d = 2500), and off conformal the scale
# SR_EOS_LAMBDAH = Λh (default: the run at its own scale, T_rel,0 = Λ).
#
# The lengths are in units of h: s_rel,0 = SR_SREL0HD (1/h)^d, which at h = 0.05 returns
# the default 10⁶ exactly (1/0.05 rounds to 20).
#
# Returns (eos, srel0, Trel0).
#
# cs2 = nothing: the conformal fluid (conformal_eos); a value: constant_cs2_eos, with a scale
# even at cs² = 1/d (the scale sets the reference volume of split, renorm_split.jl), as the
# drivers have always done with SR_CS2.
function run_fluid(; d::Integer, h::Float64, cs2=nothing, η_by_s, ζ_by_s=0.0,
                   σ::Float64=setting("SR_EOS_SIGMA"))
    # NaN: not set
    trelh = setting("SR_TRELH", NaN)
    srel0hd = setting("SR_SREL0HD", NaN)
    lambdah = setting("SR_EOS_LAMBDAH", NaN)
    if !isnan(trelh) && !isnan(srel0hd)
        error("SR_TRELH and SR_SREL0HD both set: the temperature of a run is one of them " *
              "(docs/inputs_plan.tex)")
    end

    conformal = cs2 === nothing
    if conformal && !isnan(lambdah)
        error("SR_EOS_LAMBDAH: the conformal fluid has no scale (set SR_CS2 for one)")
    end
    ih = 1 / h

    # the scale off conformal: Λh if given, else the run's own state
    fluid(; s_Λ=nothing, Λ=nothing) =
        conformal ? conformal_eos(d; σ, η_by_s, ζ_by_s) :
        constant_cs2_eos(; d, cs2, σ, s_Λ, Λ, η_by_s, ζ_by_s)
    Λset = isnan(lambdah) ? nothing : lambdah * ih

    if !isnan(trelh)
        Trel0 = trelh * ih
        eos = fluid(; Λ=Λset === nothing ? Trel0 : Λset)
        srel0 = srel_of_trel(eos, Trel0)
    else
        srel0 = (isnan(srel0hd) ? 2500.0 : srel0hd) * ih^d
        eos = Λset === nothing ? fluid(; s_Λ=srel0) : fluid(; Λ=Λset)
        Trel0 = trel_of_srel(eos, srel0)
    end
    return (eos=eos, srel0=srel0, Trel0=Trel0)
end

# s_rel at the rest-frame temperature T: σ T^d (T/Λ)^x.
function srel_of_trel(eos::ConstantCs2EOS, T::Float64)
    x = 1 / eos.cs2_val - eos.d
    scale = isnan(eos.Λ) ? 1.0 : (T / eos.Λ)^x
    return eos.σ * T^eos.d * scale
end

# ── The numbers of a fluid, printed and recorded (docs/inputs_plan.tex, amendments) ─
# σ₁(d), the σ of one massless boson: (d+1) Γ((d+1)/2) ζ(d+1)/π^((d+1)/2).
function sigma_one(d::Integer)
    d == 2 && return 3 * 1.2020569031595942 / (2π)           # 3ζ(3)/(2π)
    d == 3 && return 2π^2 / 45
    error("sigma_one: d = 2 or 3")
end

# g_eff = σ/σ₁(d), the number of massless bosons with the fluid's entropy.
g_eff(eos::ConstantCs2EOS) = eos.σ / sigma_one(eos.d)

# η̂ = ℓ/ℓ_T = (η/s)/c_s and ζ̂ = (ζ/s)/c_s: the viscous length ℓ = ν/c_s against the
# thermal length ℓ_T = 1/T_rel.
eta_hat(eos::ConstantCs2EOS) = eos.ηs / sqrt(eos.cs2_val)
zeta_hat(eos::ConstantCs2EOS) = eos.ζs / sqrt(eos.cs2_val)

# The noise ratio ℓ/ℓ_Q = σ^(1/d) η̂ (ℓ_Q = s^(−1/d), the entropy spacing).
noise_ratio(eos::ConstantCs2EOS) = eos.σ^(1 / eos.d) * eta_hat(eos)

# The loop parameter of two dimensions, the shear part only: δν/ν = 1/(16π σ (η/s)²) ln(Λ/k).
loop_shear(eos::ConstantCs2EOS) = 1 / (16π * eos.σ * eos.ηs^2)

# The physical entropy of a particle: the label at the tree level and with split (whose
# label is the target's entropy); the target entropy S_t with sscheme, whose label
# s = S_t − Δ is not an entropy.
entropy_of(pa) = SSCHEME ? pa.St : pa.s

# The EOS knows its dimension: it must be the run's.
function check_eos_dim(eos::ConstantCs2EOS, params)
    if eos.d != params.phys_dim
        error("the equation of state is of d = $(eos.d), the run of phys_dim = $(params.phys_dim)")
    end
    return nothing
end
check_eos_dim(eos::AbstractEOS, params) = nothing

# The parameters of the equation of state and the physical dimension, for the run record
# (.h5 attributes).
eos_meta(params, eos::ConstantCs2EOS) = (phys_dim=params.phys_dim, sim_dim=sim_dim(params),
                                         cs2=eos.cs2_val, sigma=eos.σ, s_Lambda=eos.sΛ,
                                         Lambda=eos.Λ, A=eos.A, T_scale=eos.T_scale,
                                         etahat=eta_hat(eos), zetahat=zeta_hat(eos),
                                         eta_by_s=eta_by_s(eos), zeta_by_s=zeta_by_s(eos),
                                         geff=g_eff(eos), ell_over_ellQ=noise_ratio(eos),
                                         loop_shear=loop_shear(eos))

pressure(eos::ConstantCs2EOS, e::Float64) = eos.cs2_val * e

# Relativistic temperature
#
# (exponent 1/4 for c² = 1/3: two square roots; 1/3 for c² = 1/2: cbrt; both much cheaper
# than the power)
function Trel(eos::ConstantCs2EOS, e::Float64)
    if eos.cs2_val == 1/3
        return eos.T_scale * sqrt(sqrt(e))
    elseif eos.cs2_val == 1/2
        return eos.T_scale * cbrt(e)
    else
        return eos.T_scale * e^(eos.cs2_val / (1.0 + eos.cs2_val))
    end
end

# Sound speed squared (two-arg form for generic EOS; one-arg shortcut for ConstantCs2EOS)
cs2(eos::ConstantCs2EOS, e::Float64) = eos.cs2_val
cs2(eos::ConstantCs2EOS) = eos.cs2_val

# Specific transport coefficients, η/s and ζ/s (the inputs of a run, stored as given)
eta_by_s(eos::ConstantCs2EOS) = eos.ηs
zeta_by_s(eos::ConstantCs2EOS) = eos.ζs

# The bulk viscosity of the stochastic step (dimension.tex, "The bulk viscosity").
#
# The in-plane step carries the shear of the d − 2 unresolved directions in the bulk
# channel,
#   ζ_eff = ζ + 2η(1/2 − 1/d)   (= ζ at d = d_s = 2).
#
# It is floored at ε η: the Hastings-corrected stress move needs a full-rank noise (shear
# and bulk), and with ζ_eff = 0 its Jacobian is singular (acceptance 0).
#   ζ_eff/s = max(ζ/s + 2(η/s)(1/2 − 1/d), ε η/s),
#   ε = SPH_ZETA_FLOOR (default 0.01; 0: no floor).
const ZETA_FLOOR = setting("SPH_ZETA_FLOOR")
zeta_eff_by_s(eos::AbstractEOS, d::Integer) =
    max(zeta_by_s(eos) + 2eta_by_s(eos) * (1 / 2 - 1 / d), ZETA_FLOOR * eta_by_s(eos))

# Relativistic entropy density: s_rel = (e+p)/T_rel  (thermodynamic identity)
srel(eos::ConstantCs2EOS, e::Float64) = (e + pressure(eos, e)) / Trel(eos, e)

# The rest-frame temperature of the target fluid at the rest-frame entropy density s_rel
# (docs/inputs.tex, T_rel,0 of a run): the equation of state alone, the same for every
# Hamiltonian.
#
# s_rel(e) is monotonic: bisection in e.
function e_of_srel(eos::AbstractEOS, s::Float64)       # the rest-frame energy density at s
    lo, hi = 0.0, 1.0
    while srel(eos, hi) < s
        hi *= 2
    end
    for _ in 1:200
        mid = (lo + hi) / 2
        if srel(eos, mid) < s
            lo = mid
        else
            hi = mid
        end
        hi - lo <= 1e-15 * hi && break
    end
    return (lo + hi) / 2
end
trel_of_srel(eos::AbstractEOS, s::Float64) = Trel(eos, e_of_srel(eos, s))

# ─────────────────────────────────────────────────────────────────────────────

mutable struct Particle
    # the particle variables
    x::SVector{2,Float64}   # position
    s::Float64              # entropy per particle (the S-scheme: the label)
    m::SVector{2,Float64}   # momentum per particle

    # the input of the EOS solve (particle_volumes!): nothing is smoothed, only n_a is a
    # kernel sum
    S::Float64              # entropy density S_a = s_a/V_a (the S-scheme: the target's, St/V_a)
    M::SVector{2,Float64}   # momentum density M_a = m_a/V_a

    # the state (solve_eos!)
    e::Float64              # internal energy density (also the start of the Newton solve)
    p::Float64              # pressure
    T::Float64              # T = T_rel/γ = (e+p)/S = ∂H/∂s_a (density-frame temperature)
    γ::Float64              # Lorentz factor γ = sqrt(1 + u²)
    V::Float64              # the particle volume 1/n_a
    H::Float64              # the particle energy H(s_a, m_a, V_a)
    v::SVector{2,Float64}   # the particle velocity ∂H/∂m_a
    St::Float64             # target entropy γ s(T_rel) V (sscheme; = s_a otherwise)
end

Particle(x::SVector{2,Float64}, s::Float64) = Particle(x, s, zero(SVector{2,Float64}))

Particle(x::SVector{2,Float64}, s::Float64, m::SVector{2,Float64}) =
    Particle(x, s, m,
             0.0, zero(SVector{2,Float64}),              # S, M
             0.0, 0.0, 0.0, 1.0,                         # e, p, T, γ
             NaN, NaN, zero(SVector{2,Float64}), s)      # V, H, v, St

function kernel_W(r::Float64, h::Float64, ::WendlandC2_2D)::Float64
    q = r / h
    q >= 2.0 && return 0.0
    return (7.0 / (4π * h^2)) * (1.0 - q/2.0)^4 * (1.0 + 2.0*q)
end

kernel_W(r::Float64, h::Float64) = kernel_W(r, h, WendlandC2_2D())

# Wendland C4 in 2D, support 2h:  W = 9/(4π h²) (1 − q/2)⁶ (1 + 3q + 35q²/12),  q = r/h
function kernel_W(r::Float64, h::Float64, ::WendlandC4_2D)::Float64
    q = r / h
    q >= 2.0 && return 0.0
    return (9.0 / (4π * h^2)) * (1.0 - q/2.0)^6 * (1.0 + 3.0*q + 35.0*q^2/12.0)
end
function kernel_gradW(r_vec::SVector{2,Float64}, r::Float64, h::Float64, ::WendlandC4_2D)
    q = r / h
    (q >= 2.0 || r < 1e-10) && return SVector(0.0, 0.0)
    C = 9.0 / (4π * h^2)
    dWdr = -(14.0/3.0) * C * q * (1.0 + 2.5*q) * (1.0 - q/2.0)^5 / h
    return dWdr / r .* r_vec
end

function kernel_gradW(r_vec::SVector{2,Float64}, r::Float64, h::Float64, ::WendlandC2_2D)
    q = r / h
    (q >= 2.0 || r < 1e-10) && return SVector(0.0, 0.0)
    C = 7.0 / (4π * h^2)
    dWdr = -5C * q * (1 - q/2)^3 / h
    return dWdr / r .* r_vec
end

kernel_gradW(rv, r, h) = kernel_gradW(rv, r, h, WendlandC2_2D())

# Wendland C6 in 2D, support 2h:
#   W = 78/(28π h²) (1 − q/2)⁸ (1 + 4q + 25q²/4 + 4q³),  q = r/h
function kernel_W(r::Float64, h::Float64, ::WendlandC6_2D)::Float64
    q = r / h
    q >= 2.0 && return 0.0
    return (78.0 / (28π * h^2)) * (1.0 - q/2.0)^8 * (1.0 + 4.0*q + 6.25*q^2 + 4.0*q^3)
end
function kernel_gradW(r_vec::SVector{2,Float64}, r::Float64, h::Float64, ::WendlandC6_2D)
    q = r / h
    (q >= 2.0 || r < 1e-10) && return SVector(0.0, 0.0)
    s = q / 2
    C = 78.0 / (28π * h^2)
    dWdr = -22.0 * C * s * (1 + 7s + 16s^2) * (1 - s)^7 / (2h)
    return dWdr / r .* r_vec
end

function minimum_image(r::SVector{2,Float64}, L::SVector{2,Float64})
    r .- L .* round.(r ./ L)
end

# Given the entropy density S = s_rel γ and the momentum density M = (e+p) γ² v = w γ u
# (the density-frame T^{0i}; sph2.tex §II.4), find the rest-frame energy density e.
#
# With w = e + p and G ≡ w γ:  M = G u and γ² = 1 + u²  ⇒  G⁴ − w² G² − w² M² = 0, so
#   G(w, M) = √[(w² + √(w⁴ + 4 w² M²))/2],   γ = G/w,   u = M/G,   v = u/γ = M w/G².
#
# The residual is f(e) = G/T_rel − S.
function eos_wgamma(w::Float64, M::Float64)
    R = sqrt(w^4 + 4 * w^2 * M^2)
    G = sqrt((w^2 + R) / 2)
    dGdw = (w + (w^3 + 2 * w * M^2) / R) / (2G)       # from G² = (w² + R)/2
    return G, dGdw
end

# Newton solve of G(w(e), |M|)/T_rel(e) = S for the rest-frame energy density e, from the
# warm start e0 (cold start e ~ S if e0 ≤ 0).
#
# Pure: used by solve_eos! and particle_energy.
function eos_newton(S_in::Float64, M_mag::Float64, e0::Float64, eos::AbstractEOS;
                    tol=1e-12, maxiter=50, verbose=false)
    e = e0 > 0.0 ? e0 : S_in
    for iter in 1:maxiter
        w = e + pressure(eos, e)
        G, Gw = eos_wgamma(w, M_mag)
        T = Trel(eos, e)
        f = G / T - S_in
        verbose && @printf("  iter %2d:  e = %+.12e   f = %+.4e\n", iter, e, f)
        abs(f) < tol * S_in && break

        # f'(e) = [G'(w)(1 + cs²) − G cs²/w] / T,  using dT/de = cs² T/w
        c2 = cs2(eos, e)
        fp = (Gw * (1.0 + c2) - G * c2 / w) / T
        Δe = f / fp
        while e - Δe ≤ 0.0          # keep e positive; bisect toward zero if needed
            Δe *= 0.5
        end
        e -= Δe
    end
    return e
end

# The state of a particle at its smoothed fields, through the forward map particle_forward
# (pointwise.jl).
function solve_eos!(pa::Particle, eos::AbstractEOS; tol=1e-12, maxiter=50, verbose=false)
    SSCHEME && return sscheme_solve!(pa, eos)
    S = pa.S
    st = particle_forward(pa.s, S, pa.M, pa.e, eos; γ0=pa.γ, tol, maxiter, verbose)
    pa.e = st.e
    pa.p = st.p
    pa.T = st.T          # T = T_rel/γ = (e+p)/S
    pa.γ = st.γ

    # s_a (H/S), v = (v/S) S: the order of operations of before (bit-identical)
    vS = st.v / S
    pa.H = pa.s * st.HS
    pa.v = vS * pa.S
end

function update_thermodynamics!(particles::Vector{Particle}, eos::AbstractEOS)
    Threads.@threads for pa in particles
        solve_eos!(pa, eos)
    end
end
