# testlinear_modes.jl — the exact linearized modes of the moving fluid (src/linear_modes.jl;
# docs/gravity.tex, app:moving; docs/moving_modes.md):
#   1. the frequencies against docs/moving_modes_ref.py (the numbers it prints);
#   2. the first-order damping against Eq. mv:damp (gravity.tex, "The moving fluid");
#   3. at v = 0 the sound wave ω_R = √(c_s²k² − Γ²) and the shear rate ηk²/w, at w ≠ 1;
#   4. a general v: the frequencies depend on |v|, |k| and the angle between them only;
#   5. the eigenvectors are orthogonal in χ0 (transpose, no conjugation), and D ≥ 0;
#   6. χ0 is ∂(E, M)/∂β_μ, by finite differences, and state_of_beta inverts beta_of_state.

haskey(ENV, "SPH_RENORM") || (ENV["SPH_RENORM"] = "0")
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
using LinearAlgebra, StaticArrays, Printf

fails = 0
function check(ok, what)
    global fails
    ok || (fails += 1)
    println(ok ? "  PASS  " : "  FAIL  ", what)
end

sortω(ω) = sort(collect(ω); by=z -> (round(real(z); digits=9), imag(z)))

# ── 1. Against the reference script ──────────────────────────────────────────
# (v, kx, ky, c_s², d, η, ζ, T, s, the exact ω sorted)
const REF = [
    ((0.0, 0.0), 0.3, 0.0, 0.5, 2, 0.02, 0.01, 1.0, 1.0,
     [-0.212127738638774 - 0.00135im, 0 - 0.0018im, 0.212127738638774 - 0.00135im]),
    ((0.6, 0.0), 0.3, 0.0, 0.5, 2, 0.02, 0.0, 1.0, 1.0,
     [-0.0558092053242119 - 0.00241459274814458im, 0.18 - 0.0009216im,
      0.275321400446163 - 0.000159484818924962im]),
    ((0.6, 0.0), 0.0, 0.3, 0.5, 2, 0.02, 0.01, 1.0, 1.0,
     [-0.187403344892925 - 0.00160619996121956im, 0 - 0.00143997366471137im,
      0.187403344892925 - 0.00160619996121957im]),
    ((0.8, 0.0), 0.2, 0.25, 0.3, 3, 0.02, 0.03, 1.0, 1.0,
     [0.0350111513263486 - 0.00367249546956682im, 0.159997144240219 - 0.00092260541952462im,
      0.242219427205708 - 0.00104531621988926im]),
    ((0.8, 0.0), 0.0, 2π, 0.5, 2, 0.02, 0.0, 1.0, 1.0,
     [-3.14377181392552 - 0.50497677753373im, 0 - 0.488313864602406im,
      3.1437718139255 - 0.504976777533732im]),
    ((0.8, 0.0), 2π, 0.0, 0.5, 2, 0.02, 0.0, 1.0, 1.0,
     [1.34857652385715 - 1.0418987803302im, 5.02654824574367 - 0.170546764050824im,
      6.04340619047183 - 0.021198034051334im]),
    ((0.5, -0.3), 1.7, -2.2, 0.4, 2, 0.05, 0.02, 1.3, 0.7,
     [-0.304336372526091 - 0.618233641344536im, 1.50602746068237 - 0.241588549737206im,
      2.40553113406594 - 0.0729791166326385im]),
]

println("1. the exact frequencies against docs/moving_modes_ref.py")
let worst = 0.0
    for (v, kx, ky, cs2, d, η, ζ, T, s, ωref) in REF
        m = linear_modes(T, s, cs2, η, ζ, SVector(v), SVector(kx, ky); d)
        err = maximum(abs.(sortω(m.omega) .- ωref)) / hypot(kx, ky)
        worst = max(worst, err)
    end
    check(worst < 1e-12, @sprintf("|Δω|/k = %.1e", worst))
end

# ── 2. The first order against Eq. mv:damp ───────────────────────────────────
# v along x, w = T s; the ideal frequencies from Eq. mv:quadratic, the damping
# Γ = Γ'/(γ(1 + v ∂Ω/∂k'_x)), as examples/sound.jl, wave_hydro_moving.
function mv_damp(v, kx, ky, cs2, η, ζ, d, w)
    γ = 1 / sqrt(1 - v^2)
    Γs = (2 * (1 - 1 / d) * η + ζ) / w
    a = 1 - cs2 * v^2
    b = -2 * v * kx * (1 - cs2)
    c = kx^2 * (v^2 - cs2) - cs2 * ky^2 / γ^2
    out = ComplexF64[]
    for sg in (1, -1)
        ω = (-b + sg * sqrt(b^2 - 4a * c)) / (2a)
        Ω = γ * (ω - v * kx)
        kxp = γ * (kx - v * ω)
        push!(out, ω - im * Γs * (kxp^2 + ky^2) / 2 / (γ * (1 + v * cs2 * kxp / Ω)))
    end
    ω = v * kx
    kxp = γ * (kx - v * ω)
    push!(out, ω - im * η / w * (kxp^2 + ky^2) / γ)
    return out
end

println("2. the first-order damping against Eq. mv:damp")
let worst = 0.0
    for v in (0.3, 0.6, 0.8), (kx, ky) in ((2π, 0.0), (0.0, 2π), (1.3, 2.1), (-1.0, 0.4)),
        (cs2, d) in ((0.5, 2), (1 / 3, 3))

        T, s, η, ζ = 1.2, 0.8, 0.03, 0.01
        m = linear_modes(T, s, cs2, η, ζ, SVector(v, 0.0), SVector(kx, ky); d)
        ref = mv_damp(v, kx, ky, cs2, η, ζ, d, T * s)
        err = maximum(abs.(sortω(m.omega1) .- sortω(ref))) / hypot(kx, ky)
        worst = max(worst, err)
    end
    check(worst < 1e-12, @sprintf("|Δω1|/k = %.1e", worst))
end

# the kinds: the shear mode at v·k, the sound modes on either side
let m = linear_modes(1.0, 1.0, 0.5, 0.02, 0.0, SVector(0.8, 0.0), SVector(2π, 0.0))
    n = mode_index(m, :shear)
    ok = abs(real(m.omega1[n]) - 0.8 * 2π) < 1e-12 &&
         real(m.omega1[mode_index(m, :sound_plus)]) > real(m.omega1[n]) &&
         real(m.omega1[mode_index(m, :sound_minus)]) < real(m.omega1[n])
    check(ok, "the kinds of the modes by their ideal limits")
end

# ── 3. At rest ───────────────────────────────────────────────────────────────
println("3. at rest, w = 0.96")
let T = 1.2, s = 0.8, cs2 = 0.5, η = 0.03, ζ = 0.01, d = 2, k = 2.5
    w = T * s
    m = linear_modes(T, s, cs2, η, ζ, SVector(0.0, 0.0), SVector(k, 0.0); d)
    Γ = (2 * (1 - 1 / d) * η + ζ) / w * k^2 / 2
    ωs = m.omega[mode_index(m, :sound_plus)]
    ωη = m.omega[mode_index(m, :shear)]
    err = max(abs(ωs - (sqrt(cs2 * k^2 - Γ^2) - im * Γ)), abs(ωη + im * η * k^2 / w))
    check(err < 1e-12, @sprintf("sound and shear exactly (%.1e)", err))
end

# ── 4. A general v ───────────────────────────────────────────────────────────
println("4. rotation")
let worst = 0.0
    for θ in (0.7, 2.0, -1.1)
        c, sn = cos(θ), sin(θ)
        R = SMatrix{2,2}(c, sn, -sn, c)
        v, k = SVector(0.8, 0.0), SVector(0.2, 0.25)
        a = linear_modes(1.0, 1.0, 0.3, 0.02, 0.03, v, k; d=3)
        b = linear_modes(1.0, 1.0, 0.3, 0.02, 0.03, R * v, R * k; d=3)
        worst = max(worst, maximum(abs.(sortω(a.omega) .- sortω(b.omega))))
    end
    check(worst < 1e-14, @sprintf("the frequencies do not change (%.1e)", worst))
end

# ── 5. Orthogonality and D ───────────────────────────────────────────────────
println("5. orthogonality, D ≥ 0")
let m = linear_modes(1.3, 0.7, 0.4, 0.05, 0.02, SVector(0.5, -0.3), SVector(1.7, -2.2))
    N = transpose(m.beta) * m.chi0 * m.beta
    off = maximum(abs(N[i, j]) for i in 1:3, j in 1:3 if i != j) / minimum(abs.(diag(N)))
    check(off < 1e-12, @sprintf("δβ_mᵀ χ0 δβ_n, m ≠ n (%.1e)", off))
    check(minimum(eigvals(Symmetric(Matrix(m.D)))) > -1e-14, "D ≥ 0")
    check(all(imag.(m.omega) .<= 1e-14), "Im ω ≤ 0")

    # the amplitude of a mode in its own densities is 1, in the others' 0
    A = [mode_amplitude(m, i, mode_densities(m, j)) for i in 1:3, j in 1:3]
    check(maximum(abs.(A - I)) < 1e-12, "mode_amplitude projects the modes")
end

# ── 6. The first order: eigenvalues and eigenvectors ─────────────────────────
# Against the exact modes the first-order eigenvalues and eigenvectors (through the
# projector P_n = χ0 δβ_n δβ_nᵀ/(δβ_nᵀ χ0 δβ_n), free of the normalization) err at second
# order in η; the ideal eigenvectors at first.
println("6. the first order: errors O(η²), the ideal eigenvectors O(η)")
let T = 1.0, s = 1.0, cs2 = 0.5, v = SVector(0.8, 0.0)
    proj(m, n, b) = (m.chi0 * b) * transpose(b) / (transpose(b) * m.chi0 * b)
    function errs(η, k)
        m = linear_modes(T, s, cs2, η, 0.3η, v, k)
        eω = maximum(abs.(m.omega1 .- m.omega)) / norm(k)
        e1 = maximum(norm(proj(m, n, m.beta1[:, n]) - proj(m, n, m.beta[:, n])) for n in 1:3)
        e0 = maximum(norm(proj(m, n, m.beta0[:, n] .+ 0im) - proj(m, n, m.beta[:, n]))
                     for n in 1:3)
        return eω, e1, e0
    end
    for k in (SVector(2π, 0.0), SVector(0.0, 2π), SVector(1.3, 2.1))
        a = errs(0.004, k)
        b = errs(0.002, k)
        r = a ./ b
        @printf("   k = (%.2f, %.2f): halving η divides the errors by  ω1 %.2f  δβ1 %.2f  δβ0 %.2f\n",
                k..., r...)
        check(r[1] > 3.5 && r[2] > 3.5 && 1.8 < r[3] < 2.2,
              "the first order is O(η²), the ideal eigenvectors O(η)")
    end
end

# ── 7. χ0 and the state ──────────────────────────────────────────────────────
println("7. χ0 = ∂(E, M)/∂β, and the state of β")
let T = 1.3, s = 0.7, cs2 = 0.4, v = SVector(0.5, -0.3), d = 2
    # E = w γ² − p, M = w γ² v, with s ∝ T^{1/c_s²}, w = T s, p = c_s² w/(1 + c_s²)
    # (the constant-c_s² fluid: dp = s dT)
    function densities(β)
        Tb, u = state_of_beta(β)
        sb = s * (Tb / T)^(1 / cs2)
        wb = Tb * sb
        p = cs2 * wb / (1 + cs2)
        return SVector(wb * u[1]^2 - p, wb * u[1] * u[2], wb * u[1] * u[3])
    end
    β = beta_of_state(T, v)
    Tb, u = state_of_beta(β)
    γ = 1 / sqrt(1 - dot(v, v))
    check(abs(Tb - T) < 1e-14 && norm(u - SVector(γ, γ * v[1], γ * v[2])) < 1e-14,
          "state_of_beta inverts beta_of_state")

    h = 1e-6
    J = hcat([(densities(β + h * I[1:3, i]) - densities(β - h * I[1:3, i])) / 2h
              for i in 1:3]...)
    m = linear_modes(T, s, cs2, 0.0, 0.0, v, SVector(1.0, 0.0); d)
    err = maximum(abs.(J - m.chi0)) / maximum(abs.(m.chi0))
    check(err < 1e-8, @sprintf("χ0 by finite differences (%.1e)", err))
end

println(fails == 0 ? "testlinear_modes.jl: all pass" : "testlinear_modes.jl: $fails FAIL")
exit(fails == 0 ? 0 : 1)
