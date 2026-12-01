# linear_modes.jl — the exact linearized modes of density-frame hydrodynamics around a
# uniform fluid moving at a velocity v (any direction), at one wave vector k (docs/gravity.tex,
# app:moving; docs/moving_modes.md; the reference docs/moving_modes_ref.py).  No particles.
#
# The variables are δβ_μ = (δβ_0, δβ_x, δβ_y), lower indices, metric (−,+,+), β^μ = u^μ/T.
# For a wave e^{i k·x − iωt}
#
#     ω χ0 δβ = (k_j χ^j − i D) δβ,
#
#   χ^{μνρ} = ∂T^{μν}/∂β_ρ = w T [g^{μν}u^ρ + g^{μρ}u^ν + g^{νρ}u^μ + (3 + 1/c_s²) u^μ u^ν u^ρ],
#   χ0 = χ^{0νρ}, the susceptibility of the moving fluid (the weight), and χ^j the fluxes;
#   D^{in} = T κ^{ijmn}(v) k_j k_m and D^{0ν} = 0 (the energy equation is exact).
#
# The matrices are complex symmetric: the left eigenvector of a mode is the transpose of the
# right one, without conjugation, and δβ_mᵀ χ0 δβ_n = 0 for m ≠ n.  D ≥ 0, so Im ω ≤ 0.
#
# The conserved densities of mode n are δU = (δE, δM_x, δM_y) = χ0 δβ_n, and the amplitude
# of mode n in a measured δU is δβ_nᵀ δU / (δβ_nᵀ χ0 δβ_n).

# One k, one background state.  The modes are in the order of their ideal frequencies.
struct LinearModes
    omega::SVector{3,ComplexF64}         # exact, Im ≤ 0
    omega1::SVector{3,ComplexF64}        # the ideal frequency − i (the first-order damping)
    beta::SMatrix{3,3,ComplexF64,9}      # the exact right eigenvectors δβ_μ, in columns
    beta0::SMatrix{3,3,Float64,9}        # the ideal eigenvectors
    chi0::SMatrix{3,3,Float64,9}         # the susceptibility, the weight
    D::SMatrix{3,3,Float64,9}            # the viscous matrix
    kind::SVector{3,Symbol}              # :sound_minus, :shear, :sound_plus (the ideal limit)
end

# χ0, A = k_j χ^j and D, for a fluid at rest-frame temperature T and entropy density s,
# moving at v, with the viscosities η and ζ themselves (η = (η/s) s); d is the physical
# dimension.
function linear_matrices(T, s, cs2, eta, zeta, v::SVector{2}, k::SVector{2}; d=2)
    w = T * s
    v2 = dot(v, v)
    γ = 1 / sqrt(1 - v2)
    u = SVector(γ, γ * v[1], γ * v[2])                      # u^μ
    g = SVector(-1.0, 1.0, 1.0)                             # the diagonal of g^{μν}
    δ(a, b) = a == b ? g[a] : 0.0
    χ(a, b, c) = w * T * (δ(a, b) * u[c] + δ(a, c) * u[b] + δ(b, c) * u[a] +
                          (3 + 1 / cs2) * u[a] * u[b] * u[c])

    chi0 = SMatrix{3,3}(χ(1, b, c) for b in 1:3, c in 1:3)
    A = SMatrix{3,3}(k[1] * χ(2, b, c) + k[2] * χ(3, b, c) for b in 1:3, c in 1:3)

    # κ^{ijmn}(v) (vischydro/theory.tex, shear_kappa_ijmn and bulk_kappa_ijmn), with
    # Λ̂^{ij} = δ^{ij} − v^i v^j
    L = SMatrix{2,2}(1.0I) - v * v'
    PL = 1 - cs2 * v2
    LPL = -cs2 * (v * v') / γ^2 + L / d
    PLPL = (d - 1) / d * (cs2 * v2)^2 + (1 - cs2 * v2)^2 / d
    function κ(i, j, m, n)
        shear = (L[i, m] * L[j, n] + L[j, m] * L[i, n]) / 2 -
                L[i, j] * LPL[m, n] / PL - L[m, n] * LPL[i, j] / PL +
                PLPL / PL^2 * L[i, j] * L[m, n]
        return 2 * eta * shear + zeta * L[i, j] * L[m, n] / PL^2
    end
    Dk(i, n) = T * sum(κ(i, j, m, n) * k[j] * k[m] for j in 1:2, m in 1:2)
    D = SMatrix{3,3}(b == 1 || c == 1 ? 0.0 : Dk(b - 1, c - 1) for b in 1:3, c in 1:3)
    return chi0, A, D
end

# The three modes at one k.  The kind of each mode comes from its ideal limit: the shear
# mode is the ideal frequency nearest v·k; of the other two, :sound_plus has the larger
# ideal frequency (branch +1 of sound.jl).
function linear_modes(T, s, cs2, eta, zeta, v::SVector{2}, k::SVector{2}; d=2)
    chi0, A, D = linear_matrices(T, s, cs2, eta, zeta, v, k; d)

    # the ideal modes: χ0 is symmetric and positive, A symmetric, so they are real
    F0 = eigen(Symmetric(Matrix(A)), Symmetric(Matrix(chi0)))
    ω0 = F0.values
    ish = argmin(abs.(ω0 .- dot(v, k)))
    rest = sort(setdiff(1:3, ish); by=i -> ω0[i])
    order = [rest[1], ish, rest[2]]
    beta0 = SMatrix{3,3}(F0.vectors[:, order])
    kind = SVector(:sound_minus, :shear, :sound_plus)

    # the first-order damping of each ideal mode
    omega1 = SVector{3}(begin
        b = beta0[:, n]
        ω0[order[n]] - im * dot(b, D * b) / dot(b, chi0 * b)
    end for n in 1:3)

    # the exact modes, each matched to the ideal mode it continues
    F = eigen(Matrix(chi0) \ (Matrix(A) - im * Matrix(D)))
    pick = [argmin(abs.(F.values .- omega1[n])) for n in 1:3]
    allunique(pick) || error("linear_modes: two exact modes match one ideal mode " *
                             "(ω = $(F.values), first order $omega1)")
    omega = SVector{3}(F.values[pick])
    beta = SMatrix{3,3,ComplexF64}(F.vectors[:, pick])
    return LinearModes(omega, omega1, beta, beta0, chi0, D, kind)
end

# The index of the mode of a kind (:shear, :sound_plus, :sound_minus).
mode_index(m::LinearModes, kind::Symbol) = findfirst(==(kind), m.kind)

# The eigenvector of mode n, exact or ideal.
mode_beta(m::LinearModes, n; exact=true) = exact ? m.beta[:, n] : m.beta0[:, n] .+ 0im

# The conserved densities (δE, δM_x, δM_y) of mode n: χ0 δβ_n.
mode_densities(m::LinearModes, n; exact=true) = m.chi0 * mode_beta(m, n; exact)

# The amplitude of mode n in the densities δU: δβ_nᵀ δU / (δβ_nᵀ χ0 δβ_n), the transpose
# without conjugation.
function mode_amplitude(m::LinearModes, n, dU; exact=true)
    b = mode_beta(m, n; exact)
    return transpose(b) * dU / (transpose(b) * m.chi0 * b)
end

# The state (T, u^μ) at β_μ: T = 1/√(−β_μβ^μ), u^μ = T β^μ (β^0 = −β_0).
function state_of_beta(β::SVector{3})
    T = 1 / sqrt(β[1]^2 - β[2]^2 - β[3]^2)
    return T, SVector(-T * β[1], T * β[2], T * β[3])
end

# β_μ of the uniform fluid at T moving at v.
function beta_of_state(T, v::SVector{2})
    γ = 1 / sqrt(1 - dot(v, v))
    return SVector(-γ / T, γ * v[1] / T, γ * v[2] / T)
end
