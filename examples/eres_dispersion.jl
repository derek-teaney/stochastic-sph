# eres_dispersion.jl — the linear theory of the deterministic energy residual on the perfect
# hexagonal lattice (docs/energy_residual.tex, E0).
#
# On a uniform state κ_ab = γ_E C T² w_ab, and the linearized step is dβ⁰/dt = −γ_E 𝕄 β⁰,
# with 𝕄 the quadratic form of K_E/(γ_E C T²).  A plane wave β⁰ ∝ e^{ik·x} is an eigenvector,
#
#   Γ(k)/γ_E = Σ_b w_b |ρ_b(k)|²,   ρ_b(k) = (e^{ik·r_b} − 1) − Y(k)·r_b,
#   Y(k) = R⁻¹ Σ_b w_b (e^{ik·r_b} − 1) r_b,   R = Σ_b w_b r_b r_bᵀ,
#
# and for small k, on a star with no odd moments, ρ_b ≈ −(k·r_b)²/2, so
#
#   Γ(k) ≈ D_4 k⁴,   D_4 = γ_E ⟨(k̂·r)⁴⟩_w / 4 = (3/32) γ_E ⟨r⁴⟩_w   (isotropic).
#
# A single particle's β⁰ relaxes at γ_E m₀, m₀ = 𝕄_cc, the average of Γ/γ_E over the
# Brillouin zone.
#
# Run:  julia --project=. examples/eres_dispersion.jl   (prints the table of E0)
# As a library: include it and call eres_lattice_star, eres_gamma, …
using StaticArrays, LinearAlgebra, Printf
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: kernel_gradW, WendlandC4_2D

# The star of a site of the hexagonal lattice of spacing a (units of h = 1): bond vectors
# within 2h_e and the weights w_b ∝ ψ(r; h_e) (equal volumes).
function eres_lattice_star(ha, he; kernel=WendlandC4_2D())
    a = 1 / ha
    a1 = SVector(a, 0.0)
    a2 = SVector(a / 2, a * sqrt(3) / 2)
    n = ceil(Int, 3he / a) + 2
    rs = SVector{2,Float64}[]
    ws = Float64[]
    for i in -n:n, j in -n:n
        r = i * a1 + j * a2
        rr = norm(r)
        (rr > 0 && rr < 2he) || continue
        push!(rs, r)
        push!(ws, -kernel_gradW(SVector(rr, 0.0), rr, he, kernel)[1] / rr)
    end
    return rs, ws ./ sum(ws), (a1, a2)
end

# Γ(k)/γ_E on the lattice star
function eres_gamma(k::SVector{2,Float64}, rs, ws)
    R = sum(ws[b] * (rs[b] * rs[b]') for b in eachindex(rs))
    Yt = sum(ws[b] * (cis(dot(k, rs[b])) - 1) * rs[b] for b in eachindex(rs))
    Y = R \ Yt
    # Y·r without conjugation (dot conjugates its first argument)
    return sum(ws[b] * abs2((cis(dot(k, rs[b])) - 1) - transpose(Y) * rs[b])
               for b in eachindex(rs))
end

# the small-k coefficient: Γ ≈ c4 γ_E (k h_e)⁴, from the star's ⟨(k̂·r)⁴⟩ along x and along y
function eres_c4(rs, ws, he)
    cx = sum(ws[b] * rs[b][1]^4 for b in eachindex(rs)) / 4
    cy = sum(ws[b] * rs[b][2]^4 for b in eachindex(rs)) / 4
    return cx / he^4, cy / he^4
end

# the continuum value (3/32)⟨r⁴⟩_w/h_e⁴ of the kernel, ⟨r⁴⟩ = ∫ψ r⁵ dr / ∫ψ r dr
function eres_c4_continuum(; kernel=WendlandC4_2D(), n=20000)
    rr = range(0, 2; length=n + 1)[2:end]
    ψ = [-kernel_gradW(SVector(r, 0.0), r, 1.0, kernel)[1] / r for r in rr]
    return (3 / 32) * sum(ψ .* rr .^ 5) / sum(ψ .* rr)
end

# W̃(kh), the Fourier transform of the kernel normalized to 1 at k = 0 (J₀ by quadrature)
function eres_kernel_ft(kh; kernel=WendlandC4_2D(), n=4000)
    J0(x) = sum(cos(x * sin(θ)) for θ in range(0, π; length=201)[1:end-1]) / 200
    rr = range(0, 2; length=n + 1)[2:end]
    w = [StochSPH.kernel_W(r, 1.0, kernel) * r for r in rr]
    return sum(w .* J0.(kh .* rr)) / sum(w)
end

# the reciprocal vectors and the average of f(Γ(k)/γ_E) over the Brillouin zone
function eres_bz_average(f, rs, ws, (a1, a2); n=60)
    A = hcat(a1, a2)
    B = 2π * inv(A)'                       # columns b1, b2 with aᵢ·bⱼ = 2π δᵢⱼ
    s = 0.0
    for i in 0:n-1, j in 0:n-1
        k = SVector{2}(B * SVector((i + 0.5) / n, (j + 0.5) / n))
        s += f(eres_gamma(k, rs, ws))
    end
    return s / n^2
end

if abspath(PROGRAM_FILE) == @__FILE__
    c4c = eres_c4_continuum()
    @printf("continuum (Wendland C4): Γ ≈ c4 γ_E (k h_e)⁴, c4 = (3/32)⟨r⁴⟩/h_e⁴ = %.5f\n", c4c)
    @printf("%5s %6s %6s %9s %9s %8s\n", "h/a", "h_e/h", "n_b", "c4 (x)", "c4 (y)", "m₀")
    for ha in (2.0, 3.0, 4.0), he in (1.0, 0.75, 0.5)
        rs, ws, latt = eres_lattice_star(ha, he)
        cx, cy = eres_c4(rs, ws, he)
        m0 = eres_bz_average(identity, rs, ws, latt)
        @printf("%5.1f %6.2f %6d %9.5f %9.5f %8.4f\n", ha, he, length(rs), cx, cy, m0)
    end
end
