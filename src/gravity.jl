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
#   3. the geometry of a bond (the proper length, the covariant difference).
#
# NoGravity() is flat space: every function returns its flat value, with no arithmetic,
# so that the code without a field is the code before.
#
# Stages A1 to D: a lapse, a shift and the volume factor Ψ, static or oscillating, in the
# ideal step (the force, the velocity, the proper volumes) and in the viscous step (each
# particle's term of K carries N_a; the covariant bond difference with the extrinsic
# curvature and its energy increments, viscous.jl).  Not in the viscous step: the connection
# of a static Ψ (second order around rest; gravity.tex, Stage D).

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
    abs(psi.amp) < 0.5 ||
        error("gravity: |Ψ0| = $(abs(psi.amp)) ≥ 1/2, the metric would vanish")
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
    has_psi(g) || return (dN + dN') / (2 * lapse(g, x, t))
    return extrinsic_curvature_psi(g, x, t)
end

# With Ψ (stage D), lower indices:
#   K_ij = (D_i N_j + D_j N_i − ∂_t g_ij) / 2N ,
# N_j = (1 + 2Ψ) N^j, ∂_t g_ij = 2 ∂_tΨ δ_ij, and D_i N_j = ∂_i N_j − Γ^k_ij N_k with the
# connection of g_ij = e^{2ω} δ_ij, e^{2ω} = 1 + 2Ψ:
#   Γ^k_ij N_k = N_i ∂_jω + N_j ∂_iω − δ_ij N_l ∂_lω,   ∂ω = ∂Ψ/(1 + 2Ψ) .
function extrinsic_curvature_psi(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    Ψ = psi(g, x, t)
    dΨ = psi_gradient(g, x, t)
    dtΨ = mode_rate(g.psi, x, t)
    e2ω = 1 + 2Ψ
    dω = dΨ / e2ω

    Nup = shift(g, x, t)
    Ndown = e2ω * Nup
    dNdown = 2 * dΨ * Nup' + e2ω * shift_gradient(g, x, t)       # ∂_i N_j, row i
    Γ = Ndown * dω' + dω * Ndown' - dot(Ndown, dω) * SMatrix{2,2,Float64,4}(I)
    DN = dNdown - Γ
    metric_rate = 2 * dtΨ * SMatrix{2,2,Float64,4}(I)
    return (DN + DN' - metric_rate) / (2 * lapse(g, x, t))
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
    has_psi(g) || return acc + on_energy + on_momentum

    # Ψ in |p| = |m|/√(1 + 2Ψ): −N ∂E/∂x = N |v̂| |p̂| ∇Ψ/(1 + 2Ψ) = N (v̂·m) ∇Ψ/s³, with
    # pa.v = v̂ the velocity in the orthonormal frame and s = √(1 + 2Ψ) (gravity.tex,
    # Eq. pdot, the kinetic term)
    s = metric_scale(g, pa.x, t)
    kinetic = lapse(g, pa.x, t) * dot(pa.v, pa.m) / s^3 * psi_gradient(g, pa.x, t)
    return acc + on_energy + on_momentum + kinetic
end

# ── The volume factor Ψ (stage D) ────────────────────────────────────────────
# g_ij = (1 + 2Ψ) δ_ij.  A length dx is √(1 + 2Ψ) |dx| proper: the scale of the metric.
has_psi(::NoGravity) = false
has_psi(g::NewtonianGravity) = is_on(g.psi)

psi(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64) = mode_value(g.psi, x, t)
function psi_gradient(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    return mode_gradient(g.psi, x, t)
end
function metric_scale(g::NewtonianGravity, x::SVector{2,Float64}, t::Float64)
    return sqrt(1 + 2 * psi(g, x, t))
end

# The time of the volumes: Ψ that depends on time needs it (no hidden clock); a static Ψ
# does not.
function psi_time(g::NewtonianGravity, t)
    t === nothing || return Float64(t)
    is_static(g.psi) && return 0.0
    error("gravity: the volumes in a Ψ that depends on time need the time (t = …)")
end

# The coordinate cutoff of the neighbour search, over 2h: a bond of proper length 2h is at
# most 2h/√(1 − 2|Ψ|max) long in the coordinates (gravity.tex, rule "Smooth fields").
cutoff_scale(::NoGravity) = 1.0
cutoff_scale(g::NewtonianGravity) = has_psi(g) ? 1 / sqrt(1 - 2 * g.psimax) : 1.0

# The proper length of the bond d = x_a − x_b (gravity.tex, Eq. proper), with the metric at
# its midpoint x_a − d/2, so that ℓ_ab = ℓ_ba exactly:
#   ℓ_ab = √(1 + 2Ψ_mid) |d| ,
# the exact proper length when Ψ is uniform (Eq. proper has its first order,
# (1 + Ψ_mid)|d|).  And its gradient with respect to x_a:
#   ∂ℓ_ab/∂x_a = √(1 + 2Ψ_mid) d/|d| + |d| ∇Ψ_mid / (2 √(1 + 2Ψ_mid)) .
function proper_length(g::NewtonianGravity, xa, d, dmag, t::Float64)
    return metric_scale(g, xa - d / 2, t) * dmag
end

function proper_length_gradient(g::NewtonianGravity, xa, d, dmag, t::Float64)
    mid = xa - d / 2
    scale = metric_scale(g, mid, t)
    return scale * d / dmag + dmag * psi_gradient(g, mid, t) / (2 * scale)
end

# ── 3. The geometry of a bond ───────────────────────────────────────────────
# Whether the slices have an extrinsic curvature (a shift, or a Ψ that depends on time):
# the viscous step then uses the covariant bond difference and delivers energies
# (viscous.jl).
has_shift(::NoGravity) = false
has_shift(g::NewtonianGravity) = is_on(g.chi) || (is_on(g.psi) && !is_static(g.psi))

# The covariant bond difference of b seen from a (gravity.tex, Eqs. covdiff and covdiffB),
# with ³Γ = 0 (Ψ = 0):
#   D_ab β = β⃗_b − β⃗_a − (w_a β^τ_a + w_b β^τ_b) (K r)_ab ,
# with the temperature of the vector transported, β^τ_b: (w_a, w_b) = (0, 1).
# Δβ = β⃗_b − β⃗_a.  (K r)_ab is by default the discrete form of a shift (gravity.tex,
# Eq. Kdiscrete; the owner's default of 2026-11-30, after Stage C), else, with Ψ or with
# DISCRETE_SHIFT_KR[] = false, K_ab r_ab with K at the midpoint of the bond.
#
# Returns (D_ab β, (K r)_ab, w_a, w_b): the traction p_ab of the bond delivers the energies
# w_a p_ab·(K r)_ab to a and w_b p_ab·(K r)_ab to b (∂K/∂β^τ, Eq. incrB).
const BETA_TAU_WEIGHTS = (0.0, 1.0)

# The default (gravity.tex, Stage C): the discrete K r of a shift,
#   (K r)_ab = (N_b − N_a − Ω_a r_ab) / (w_a N_a + w_b N_b),
# Ω_a the antisymmetric part of ∇N^i at x_a.  It equals K_ab r_ab up to the change of the
# rotation across the bond, and it makes the step keep H exactly (each traction changes it
# by −p_ab·Ω_a r_ab, which the symmetric stress sums to zero) and the equilibrium at
# coordinate rest exactly free of dissipation.  Not with Ψ, which takes K at the midpoint.
# DISCRETE_SHIFT_KR[] = false gives K at the midpoint with a shift too (the comparisons
# of gravity.tex, Stage C).
const DISCRETE_SHIFT_KR = Ref(true)

function discrete_shift_Kr(g::NewtonianGravity, xa, r, t::Float64)
    xb = xa + r
    J = shift_gradient(g, xa, t)'                    # J r = (r·∇) N
    Ω = (J - J') / 2
    ΔN = shift(g, xb, t) - shift(g, xa, t)
    wa, wb = BETA_TAU_WEIGHTS
    Nw = wa * lapse(g, xa, t) + wb * lapse(g, xb, t)
    return (ΔN - Ω * r) / Nw
end

# With Ψ the index of K_ij r^j is raised with g^ij = δ^ij/(1 + 2Ψ).  The connection of a
# static Ψ (the tangents, the transport of β_b; gravity.tex, Eqs. tangentframe and covdiff)
# is not included: around a fluid at rest it is of second order (a gradient of Ψ times a
# gradient of β), and the code is first order there (stage D).
function covariant_difference(g::NewtonianGravity, Δβ, βτa, βτb, xa, r, t::Float64)
    if DISCRETE_SHIFT_KR[] && !is_on(g.psi)
        Kr = discrete_shift_Kr(g, xa, r, t)
        wa, wb = BETA_TAU_WEIGHTS
        return Δβ - (wa * βτa + wb * βτb) * Kr, Kr, wa, wb
    end

    mid = xa + r / 2
    Kmid = extrinsic_curvature(g, mid, t)
    has_psi(g) && (Kmid = Kmid / (1 + 2 * psi(g, mid, t)))
    Kr = Kmid * r
    wa, wb = BETA_TAU_WEIGHTS
    βτ = wa * βτa + wb * βτb
    return Δβ - βτ * Kr, Kr, wa, wb
end

# ── Checks ──────────────────────────────────────────────────────────────────
# What is implemented: stages A1 to D, the three fields, static or oscillating; Ψ in the
# deterministic (tree-level) runs.
check_gravity(::NoGravity) = nothing
function check_gravity(g::NewtonianGravity)
    is_on(g.psi) && DETERMINISTIC === false &&
        error("gravity: Ψ is for deterministic runs (the tree level); stage E")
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
