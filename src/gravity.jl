# gravity.jl — the weak background in the Newtonian gauge (docs/gravity.tex, Sects.
# "The equations of motion in the Newtonian gauge" and "Implementation").
#
#   N = 1 + Φ,   N^i = ε^{ij} ∂_j χ,   g_ij = (1 + 2Ψ) δ_ij .
#
# This file is the only one that knows the gauge and the form of the fields.  The steps ask
# it for geometric ingredients at a point and a time.
#
# The fields are kept in the exact Hamiltonian H = Σ_a [N_a E_a − N^i_a p_a,i]; nothing is
# expanded in them.
#
# Three layers:
#   1. the fields at a point and a time (gravity_fields: N, ∂N, N^i, ∂_i N^j, Ψ, ∂Ψ, ∂_tΨ);
#   2. the geometry at a point (lapse, the Killing energy of a particle);
#   3. the geometry of a bond (bond_length: flat until stage D).
#
# NoGravity() is flat space: every function returns its flat value, with no arithmetic,
# so that the code without a field is the code before.
#
# Stages A1 to C: a lapse and a shift, static or oscillating, in the ideal step (the force,
# the velocity) and in the viscous step (each particle's term of K carries N_a; the covariant
# bond difference and the energy increments of the shift, viscous.jl).  The volume factor
# (stage D) stops with a message (check_gravity).

using StaticArrays
using LinearAlgebra

abstract type AbstractGravity end

# flat space
struct NoGravity <: AbstractGravity end

# One field: amp cos(k·x + phase) cos(ω t).  A static field has ω = 0.
struct FieldMode
    amp::Float64
    k::SVector{2,Float64}
    phase::Float64
    omega::Float64
end

# no field
FieldMode() = FieldMode(0.0, SVector(0.0, 0.0), 0.0, 0.0)

function FieldMode(amp, k; phase=0.0, omega=0.0)
    return FieldMode(Float64(amp), SVector{2,Float64}(k), Float64(phase), Float64(omega))
end

# N = 1 + Φ,  N^i = ε^{ij} ∂_j χ,  g_ij = (1 + 2Ψ) δ_ij
struct NewtonianGravity <: AbstractGravity
    phi::FieldMode
    psi::FieldMode
    chi::FieldMode
    psimax::Float64    # the largest |Ψ|, for the size of the cells
end

function NewtonianGravity(; phi=FieldMode(), psi=FieldMode(), chi=FieldMode())
    return NewtonianGravity(phi, psi, chi, abs(psi.amp))
end

# A static lapse alone: N = 1 + Φ0 cos(k·x + phase).
static_lapse(Φ0, k; phase=0.0) = NewtonianGravity(; phi=FieldMode(Φ0, k; phase))

# A static shift alone, N^i = ε^{ij} ∂_j χ with χ = χ0 cos(k·x + phase).  For k along y and
# phase = π this is N^x = A sin(k y) with A = χ0 k_y (gravity.tex, Eq. shear).
static_shift(χ0, k; phase=0.0) = NewtonianGravity(; chi=FieldMode(χ0, k; phase))

is_static(f::FieldMode) = f.amp == 0 || f.omega == 0
is_on(f::FieldMode) = f.amp != 0

# ── 1. The fields at a point and a time ─────────────────────────────────────
# A field and its gradient and time derivative at (x, t).
function mode_value(f::FieldMode, x::SVector{2,Float64}, t::Float64)
    θ = dot(f.k, x) + f.phase
    ct = cos(f.omega * t)
    return f.amp * cos(θ) * ct
end

function mode_gradient(f::FieldMode, x::SVector{2,Float64}, t::Float64)
    θ = dot(f.k, x) + f.phase
    ct = cos(f.omega * t)
    return -f.amp * sin(θ) * ct * f.k
end

function mode_rate(f::FieldMode, x::SVector{2,Float64}, t::Float64)
    θ = dot(f.k, x) + f.phase
    return -f.amp * cos(θ) * f.omega * sin(f.omega * t)
end

# ∂_t of the gradient
function mode_gradient_rate(f::FieldMode, x::SVector{2,Float64}, t::Float64)
    θ = dot(f.k, x) + f.phase
    return f.amp * sin(θ) * f.omega * sin(f.omega * t) * f.k
end

# Everything the steps use at one point (gravity.tex, "The pieces of the design").
struct GravityFields
    N::Float64                       # the lapse 1 + Φ
    dN::SVector{2,Float64}           # ∂_i N
    shift::SVector{2,Float64}        # N^i = ε^{ij} ∂_j χ
    dshift::SMatrix{2,2,Float64,4}   # ∂_i N^j, row i
    psi::Float64                     # Ψ
    dpsi::SVector{2,Float64}         # ∂_i Ψ
    dtpsi::Float64                   # ∂_t Ψ
end

function gravity_fields(::NoGravity, x::SVector{2,Float64}, t::Float64)
    z = SVector(0.0, 0.0)
    return GravityFields(1.0, z, z, zero(SMatrix{2,2,Float64,4}), 0.0, z, 0.0)
end

function gravity_fields(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    N = 1 + mode_value(g.phi, x, t)
    dN = mode_gradient(g.phi, x, t)

    # χ = A cos θ:  ∂_j χ = −A sin θ k_j,  ∂_i ∂_j χ = −A cos θ k_i k_j
    χ = mode_value(g.chi, x, t)
    dχ = mode_gradient(g.chi, x, t)
    shift = SVector(dχ[2], -dχ[1])                     # ε^{12} = +1
    ddχ = -χ * g.chi.k * g.chi.k'
    dshift = SMatrix{2,2,Float64,4}(ddχ[1, 2], ddχ[2, 2], -ddχ[1, 1], -ddχ[2, 1])

    psi = mode_value(g.psi, x, t)
    dpsi = mode_gradient(g.psi, x, t)
    dtpsi = mode_rate(g.psi, x, t)
    return GravityFields(N, dN, shift, dshift, psi, dpsi, dtpsi)
end

# ── 2. The geometry at a point ──────────────────────────────────────────────
# The lapse N(x, t) and its gradient, the pieces of the ideal step at stage A1.
lapse(::NoGravity, x::SVector{2,Float64}, t::Float64) = 1.0
lapse(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64) = 1 + mode_value(g.phi, x, t)

lapse_gradient(::NoGravity, x::SVector{2,Float64}, t::Float64) = SVector(0.0, 0.0)
function lapse_gradient(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    return mode_gradient(g.phi, x, t)
end

# The shift N^i = ε^{ij} ∂_j χ and its gradient, row i: ∂_i N^j.
shift(::NoGravity, x::SVector{2,Float64}, t::Float64) = SVector(0.0, 0.0)
function shift(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    dχ = mode_gradient(g.chi, x, t)
    return SVector(dχ[2], -dχ[1])                     # ε^{12} = +1
end

function shift_gradient(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    # χ = A cos θ cos ωt:  ∂_i ∂_j χ = −χ k_i k_j
    χ = mode_value(g.chi, x, t)
    ddχ = -χ * g.chi.k * g.chi.k'
    return SMatrix{2,2,Float64,4}(ddχ[1, 2], ddχ[2, 2], -ddχ[1, 1], -ddχ[2, 1])
end

# The extrinsic curvature of the slices (gravity.tex, Eq. Kshift), with Ψ = 0:
#   K_ij = (∂_i N_j + ∂_j N_i − ∂_t g_ij) / 2N = (∂_i N_j + ∂_j N_i) / 2N ,
# at the time t of the fields (the shift may oscillate, stage C).
function extrinsic_curvature(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    dN = shift_gradient(g, x, t)
    return (dN + dN') / (2 * lapse(g, x, t))
end

# The largest lapse and the largest shift anywhere at any time (compute_dt: the largest
# coordinate speed is N c_s + |N^i|).
max_lapse(::NoGravity) = 1.0
max_lapse(g::NewtonianGravity) = 1 + abs(g.phi.amp)

max_shift(::NoGravity) = 0.0
max_shift(g::NewtonianGravity) = abs(g.chi.amp) * norm(g.chi.k)

# The Killing energy of a particle, N_a E_a − N^i_a p_a,i: its term of H (gravity.tex,
# Eq. Hfull).  E_a is pa.H, the flat function of its label, momentum and volume.
killing_energy(::NoGravity, pa, t::Float64) = pa.H
function killing_energy(g::NewtonianGravity, pa, t::Float64)
    return lapse(g, pa.x, t) * pa.H - dot(shift(g, pa.x, t), pa.m)
end

# H = Σ_a (N_a E_a − N^i_a m_a,i), conserved in a static background
function total_energy(g::AbstractGravity, ps, t::Float64)
    return sum(killing_energy(g, pa, t) for pa in ps)
end

# The rate ∂H/∂t at fixed positions, momenta and labels: the work of fields that depend on
# time (stage C), Σ_a [∂_t N E_a − ∂_t N^i m_a,i].  dH/dt = ∂H/∂t along the ideal step.
energy_rate(::NoGravity, ps, t::Float64) = 0.0
function energy_rate(g::NewtonianGravity, ps, t::Float64)
    rate = 0.0
    for pa in ps
        dtN = mode_rate(g.phi, pa.x, t)
        dtχ = mode_gradient_rate(g.chi, pa.x, t)
        dtshift = SVector(dtχ[2], -dtχ[1])
        rate += dtN * pa.H - dot(dtshift, pa.m)
    end
    return rate
end

# The gravitational part of the force on particle a (gravity.tex, Eq. pdot):
#   −E_a ∂_i N + p_a,j ∂_i N^j ,
# gravity acting on the energy and the shift.  The lapse on the pressure is in the pair
# loop.
#
# acc is returned unchanged in flat space.
gravity_force(acc, ::NoGravity, pa, t::Float64) = acc
function gravity_force(acc, g::NewtonianGravity, pa, t::Float64)
    on_energy = -pa.H * lapse_gradient(g, pa.x, t)
    on_momentum = shift_gradient(g, pa.x, t) * pa.m
    return acc + on_energy + on_momentum
end

# ── 3. The geometry of a bond ───────────────────────────────────────────────
# Whether the slices have an extrinsic curvature (a shift): the viscous step then uses the
# covariant bond difference and delivers energies (viscous.jl).
has_shift(::NoGravity) = false
has_shift(g::NewtonianGravity) = is_on(g.chi)

# The covariant bond difference of b seen from a (gravity.tex, Eqs. covdiff and covdiffB),
# with ³Γ = 0 (Ψ = 0):
#   D_ab β = β⃗_b − β⃗_a − (w_a β^τ_a + w_b β^τ_b) K_ab r_ab ,
# with K_ab the extrinsic curvature at the midpoint of the bond, and the temperature of the
# vector transported, β^τ_b: (w_a, w_b) = (0, 1).  (The owner's choice of 2026-11-30, after
# the comparison with the star centre and with the average of the two temperatures,
# gravity.tex, Stage B.)  Δβ = β⃗_b − β⃗_a.
#
# Returns (D_ab β, K_ab r_ab, w_a, w_b): the traction p_ab of the bond delivers the energies
# w_a p_ab·K_ab r_ab to a and w_b p_ab·K_ab r_ab to b (∂K/∂β^τ, Eq. incrB).
const BETA_TAU_WEIGHTS = (0.0, 1.0)

# An experiment, off (gravity.tex, Stage C): the discrete K r of a shift,
#   (K r)_ab = (N_b − N_a − Ω_a r_ab) / (w_a N_a + w_b N_b),
# Ω_a the antisymmetric part of ∇N^i at x_a.  It equals K_ab r_ab up to the change of the
# rotation across the bond, and it makes the step keep H exactly (each traction changes it
# by −p_ab·Ω_a r_ab, which the symmetric stress sums to zero) and the equilibrium at
# coordinate rest exactly free of dissipation.  Not with Ψ.
const DISCRETE_SHIFT_KR = Ref(false)

function discrete_shift_Kr(g::NewtonianGravity, xa, r, t::Float64)
    xb = xa + r
    J = shift_gradient(g, xa, t)'                    # J r = (r·∇) N
    Ω = (J - J') / 2
    ΔN = shift(g, xb, t) - shift(g, xa, t)
    wa, wb = BETA_TAU_WEIGHTS
    Nw = wa * lapse(g, xa, t) + wb * lapse(g, xb, t)
    return (ΔN - Ω * r) / Nw
end

function covariant_difference(g::NewtonianGravity, Δβ, βτa, βτb, xa, r, t::Float64)
    if DISCRETE_SHIFT_KR[] && !is_on(g.psi)
        Kr = discrete_shift_Kr(g, xa, r, t)
        wa, wb = BETA_TAU_WEIGHTS
        return Δβ - (wa * βτa + wb * βτb) * Kr, Kr, wa, wb
    end

    Kr = extrinsic_curvature(g, xa + r / 2, t) * r
    wa, wb = BETA_TAU_WEIGHTS
    βτ = wa * βτa + wb * βτb
    return Δβ - βτ * Kr, Kr, wa, wb
end
# The proper length of the bond r (gravity.tex, Eq. proper): |r| until stage D.
bond_length(::AbstractGravity, r_mag::Float64) = r_mag

# ── Checks ──────────────────────────────────────────────────────────────────
# What is implemented: stages A1 to C, a lapse and a shift, static or oscillating, in both
# steps.
check_gravity(::NoGravity) = nothing
function check_gravity(g::NewtonianGravity)
    is_on(g.psi) && error("gravity: the volume factor Ψ is stage D, not implemented")
    abs(g.phi.amp) < 1 ||
        error("gravity: |Φ0| = $(abs(g.phi.amp)) ≥ 1, the lapse would vanish")
    return nothing
end

# The record of the run: the fields, in words.
function describe(g::NewtonianGravity)
    parts = String[]
    for (name, f) in (("Φ", g.phi), ("χ", g.chi), ("Ψ", g.psi))
        is_on(f) || continue
        form = "$(f.amp) cos(k·x + $(f.phase)) cos($(f.omega) t), k = $(Tuple(f.k))"
        push!(parts, "$name = $form")
    end
    return isempty(parts) ? "no field" : join(parts, "; ")
end
describe(::NoGravity) = "flat"
