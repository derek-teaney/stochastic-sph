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
# Stages A1 and A2: a static lapse, in the ideal step (the force, the velocity) and in the
# viscous step (each particle's term of K carries N_a, viscous.jl).  The shift (stage B),
# the volume factor (stage D) and fields that depend on time (stage C) stop with a message
# (check_gravity).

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

# The largest lapse anywhere at any time (compute_dt: the largest coordinate speed is
# N c_s).
max_lapse(::NoGravity) = 1.0
max_lapse(g::NewtonianGravity) = 1 + abs(g.phi.amp)

# The Killing energy of a particle, N_a E_a − N^i_a p_a,i: its term of H (gravity.tex,
# Eq. Hfull).  E_a is pa.H, the flat function of its label, momentum and volume.
killing_energy(::NoGravity, pa, t::Float64) = pa.H
killing_energy(g::NewtonianGravity, pa, t::Float64) = lapse(g, pa.x, t) * pa.H

# H = Σ_a N_a E_a, the conserved energy of a static background
function total_energy(g::AbstractGravity, ps, t::Float64)
    return sum(killing_energy(g, pa, t) for pa in ps)
end

# The gravitational part of the force on particle a, −E_a ∂_i N (gravity.tex, Eq. pdot):
# gravity acting on the energy.  The lapse on the pressure is in the pair loop.
#
# acc is returned unchanged in flat space.
gravity_force(acc, ::NoGravity, pa, t::Float64) = acc
function gravity_force(acc, g::NewtonianGravity, pa, t::Float64)
    return acc - pa.H * lapse_gradient(g, pa.x, t)
end

# ── 3. The geometry of a bond ───────────────────────────────────────────────
# The proper length of the bond r (gravity.tex, Eq. proper): |r| until stage D.
bond_length(::AbstractGravity, r_mag::Float64) = r_mag

# ── Checks ──────────────────────────────────────────────────────────────────
# What is implemented: stages A1 and A2, a static lapse in both steps.
check_gravity(::NoGravity) = nothing
function check_gravity(g::NewtonianGravity)
    is_on(g.chi) && error("gravity: the shift is stage B, not implemented")
    is_on(g.psi) && error("gravity: the volume factor Ψ is stage D, not implemented")
    is_static(g.phi) ||
        error("gravity: a lapse that depends on time is stage C, not implemented")
    abs(g.phi.amp) < 1 ||
        error("gravity: |Φ0| = $(abs(g.phi.amp)) ≥ 1, the lapse would vanish")
    return nothing
end

# The record of the run: the fields, in words.
function describe(g::NewtonianGravity)
    f = g.phi
    return "N = 1 + $(f.amp) cos(k·x + $(f.phase)) cos($(f.omega) t), k = $(Tuple(f.k))"
end
describe(::NoGravity) = "flat"
