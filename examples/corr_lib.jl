# corr_lib.jl — the correlators of the equilibrium runs against the linearized modes of the
# moving fluid: the thermodynamics of the boosted conformal fluid, the exact and first-order
# modes at the bath (src/linear_modes.jl), the measured state of each run, the correlators
# C(k,τ) of U = (E, M_x, M_y) per run with the jackknife, and the loading of one run set.
#
# Included by examples/boost_analysis.jl and examples/mode_analysis.jl, after
#   using StaticArrays, LinearAlgebra, Printf, HDF5, TOML
#   using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index

# burn-in (BOOST_BURN): at least the slowest relaxation time
const T0BURN = parse(Float64, get(ENV, "BOOST_BURN", "5.0"))
const DTS = 0.05
const TAUMAX = 100.0
const T1END = parse(Float64, get(ENV, "CL_TEND", "Inf"))   # the last time used (a window of the run)
# with a burn-in other than 5 the figures get the suffix _burn<t>

# The equation of state of the runs, e = (T/T_scale)^((1+c_s²)/c_s²), read from the first
# run of the group: c_s² = 1/3 for the runs before dimfix (8d50d04, e = T⁴), 1/2 after
# (conformal in d = 2).
#
# T_scale = 1 for the runs before the units (docs/units_plan.tex; files without the
# attribute); (3/2)^(1/3) after, s = T².
#
# The runs of one group must agree (strict); mode_analysis.jl sets it per set (strict = false).
const CS2R = Ref(NaN)
const TSCALER = Ref(NaN)
function set_eos(cs, Ts; strict=true)
    if isnan(CS2R[]) || !strict
        CS2R[] = cs
        TSCALER[] = Ts
    else
        abs(cs - CS2R[]) < 1e-12 ||
            error("runs with different cs² in one group: $(CS2R[]), $cs")
        abs(Ts - TSCALER[]) < 1e-12 ||
            error("runs with different T_scale in one group: $(TSCALER[]), $Ts")
    end
end
mean_(v) = sum(v) / length(v)

# ── thermodynamics of the boosted conformal fluid (e = (T/T_scale)^n) ─────────────────
function Uof(θ)                     # θ = (−β⁰, β^x, β^y) → (ε, M_x, M_y)
    β0 = -θ[1]
    b = SVector(θ[2], θ[3])
    T = 1 / sqrt(β0^2 - dot(b, b))
    v = b / β0
    γ2 = 1 / (1 - dot(v, v))
    e = (T / TSCALER[])^((1 + CS2R[]) / CS2R[])
    p = CS2R[] * e
    w = e + p
    SVector(w * γ2 - p, w * γ2 * v[1], w * γ2 * v[2])
end
function chi(Trel, v)               # susceptibilities per unit volume
    γ = 1 / sqrt(1 - v^2)
    θ = SVector(-γ / Trel, γ * v / Trel, 0.0)
    J = zeros(3, 3)
    for j in 1:3
        d = 1e-6 * maximum(abs, θ)
        e = SVector{3}(i == j ? d : 0.0 for i in 1:3)
        J[:, j] = (Uof(θ + e) - Uof(θ - e)) / 2d
    end
    (J + J') / 2
end
# ideal fluxes F_j(U), U = (ε, M_x, M_y): F_j = (M_j, M_x v_j + p δ_jx, M_y v_j + p δ_jy)
function vel(U)                     # conformal: M = (ε + p) v, p = c_s²(ε − M·v); solve |v|
    ε = U[1]
    M = SVector(U[2], U[3])
    m = norm(M)
    m == 0 && return (zero(M), CS2R[] * ε)
    f(x) = (ε + CS2R[] * (ε - m * x)) * x - m
    lo, hi = 0.0, 1.0
    for _ in 1:200
        mid = (lo + hi) / 2
        if f(mid) > 0
            hi = mid
        else
            lo = mid
        end
    end
    x = (lo + hi) / 2
    (M / m * x, CS2R[] * (ε - m * x))
end
# The linearized modes at the bath (src/linear_modes.jl; docs/moving.tex app:moving): the
# conformal fluid of the runs, s = (1 + c_s²) e/T, η = (η/s) s, ζ = 0, d = 2, v along x.
function bath_modes(Trel, v, etas, k)
    e = (Trel / TSCALER[])^((1 + CS2R[]) / CS2R[])
    s = (1 + CS2R[]) * e / Trel
    return linear_modes(Trel, s, CS2R[], etas * s, 0.0, SVector(v, 0.0), SVector{2}(k))
end

# The frequencies and the eigenvectors δβ_n (in columns) of an order: :exact; :first, both
# to first order in the viscosity (the ideal frequencies with their first-order damping,
# Eq. mv:damp, and the eigenvectors with their first-order correction); :minimal, the same
# frequencies with the ideal eigenvectors (the zeroth order with the secular terms resummed;
# the prediction of this script before 2026-11-30).
function modes_of(m, order)
    order === :exact && return m.omega, m.beta
    order === :first && return m.omega1, m.beta1
    order === :minimal && return m.omega1, SMatrix{3,3,ComplexF64}(m.beta0)
    error("order = $order: :exact, :first or :minimal")
end

# The predicted C(k,τ) (3×3 per τ): δU(τ) = χ0 e^{−iMτ} χ0⁻¹ δU(0), so
# C(τ) = (χ0 R) e^{−iωτ} (χ0 R)⁻¹ χ, with R the eigenvectors δβ_n in columns.  It replaces
# the ideal eigenvectors of the flux Jacobian, which were right at zeroth order only.
function predict(Trel, v, etas, k, τs; order=:first)
    m = bath_modes(Trel, v, etas, k)
    ω, R = modes_of(m, order)
    χ = chi(Trel, v)
    RU = Matrix(m.chi0 * R)
    RUinv = inv(RU)
    pred = [RU * Diagonal(exp.(-im .* ω .* τ)) * RUinv * χ for τ in τs]
    return pred, χ, collect(ω)
end

# The left eigenvector ℓ of the shear mode in U = (E, M_x, M_y) and its frequency: the
# amplitude is c = ℓᵀ δU, with ℓ = δβ (the matrices are complex symmetric), so the
# projected correlator is ℓᵀ C(τ) ℓ*.
function shear_left(Trel, v, etas, k; order=:first)
    m = bath_modes(Trel, v, etas, k)
    ω, R = modes_of(m, order)
    n = mode_index(m, :shear)
    return R[:, n], ω[n]
end

# ── the state of the fluid, measured ─────────────────────────────────────────────────────
# The hydrodynamic prediction is made at the state the run actually has.
#
# Runs with SR_BATH=nominal (since 2026-11-23): the β^μ of the HMC start and the draw,
# recorded in [start] (T0, v0), which is the requested state.
#
# Earlier runs: the conserved totals (E, M) of the start (the run record <base>.toml,
# [start] E_total, M_total; the dynamics conserves them), divided by the box volume N·vol
# and inverted through the equation of state of the run (c_s² from the run) for (T_rel, v).
#
# The requested state (S0, SR_BOOST) is not used: the equilibrium start draws at the β^μ it
# finds and that need not be the requested one (hastings_split, LOG.md).
#
# Runs without the totals (before the run records): the set-up values (meta Trel, the boost
# of the run), flagged "set-up".
function measured_state(f)
    tf = replace(f, r"\.h5$" => ".toml")
    isfile(tf) || return nothing
    t = TOML.parsefile(tf)
    st = get(t, "start", Dict())
    haskey(st, "E_total") && haskey(st, "M_total") || return nothing
    # HMC start and draw at the requested β^μ (SR_BATH=nominal): the state is that bath
    if get(st, "bath", "") == "nominal"
        vb = st["v0"]
        return (Trel=st["T0"] / sqrt(1 - vb[1]^2 - vb[2]^2), v=vb[1], vy=vb[2], how="bath")
    end
    Vbox = t["sim"]["N"] * t["sim"]["vol"]
    U = SVector(st["E_total"] / Vbox, st["M_total"][1] / Vbox, st["M_total"][2] / Vbox)
    v, p = vel(U)
    er = p / CS2R[]
    (Trel=TSCALER[] * er^(CS2R[] / (1 + CS2R[])), v=v[1], vy=v[2], how="totals")
end
# ── measured correlators ─────────────────────────────────────────────────────────────────
function files(d)
    isdir(d) || return String[]
    [joinpath(d, f)
     for f in readdir(d) if endswith(f, ".h5") && startswith(f, "equilibrium_")]
end
# U_k(t) for one run and one wave vector index: (E, M_x, M_y) from (E, ML, MT)
function useries(rec, i)
    k = rec.ks[i]
    kh = k / norm(k)
    n = length(rec.t)
    E = [rec.E[s][i] for s in 1:n]
    ML = [rec.ML[s][i] for s in 1:n]
    MT = [rec.MT[s][i] for s in 1:n]
    Mx = kh[1] .* ML .- kh[2] .* MT
    My = kh[2] .* ML .+ kh[1] .* MT
    (E, Mx, My)
end
function corr_run(rec, i, NV; stride=nothing)
    t = rec.t
    dtr = t[2] - t[1]
    stride = something(stride, max(1, round(Int, DTS / dtr)))
    i0 = findfirst(>=(T0BURN), t)
    i1 = something(findlast(<=(T1END), t), length(t))
    sel = i0:stride:i1
    us = [x[sel] for x in useries(rec, i)]
    n = length(sel)
    nl = min(round(Int, TAUMAX / (stride * dtr)), n ÷ 2)
    C = zeros(ComplexF64, 3, 3, nl + 1)
    for a in 1:3, b in 1:3, l in 0:nl
        s = 0.0im
        A = us[a]
        B = us[b]
        @inbounds for q in 1:(n - l)
            s += A[q+l] * conj(B[q])
        end
        C[a, b, l+1] = s / (n - l) / NV
    end
    (C, collect(0:nl) .* stride .* dtr)
end

# C(τ) on the uniform lag grid of spacing δ (from 0), at the lags τs: cubic (Catmull–Rom)
# interpolation in τ, elementwise
function interp_lags(C, δ, τs)
    n = size(C, 3)
    out = zeros(ComplexF64, size(C, 1), size(C, 2), length(τs))
    for (k, τ) in enumerate(τs)
        u = τ / δ
        i = clamp(floor(Int, u), 1, n - 3)
        s = u - i       # C[:, :, i+1] is at lag i δ; points i−1 … i+2
        w = (-s * (1 - s)^2 / 2, (2 - 5s^2 + 3s^3) / 2, s * (1 + 4s - 3s^2) / 2,
             -s^2 * (1 - s) / 2)
        if u < 1
            # the first interval: points 0, 1, 2 (quadratic)
            s = u
            w2 = ((1 - s) * (2 - s) / 2, s * (2 - s), s * (s - 1) / 2)
            out[:, :, k] = w2[1] .* C[:, :, 1] .+ w2[2] .* C[:, :, 2] .+ w2[3] .* C[:, :, 3]
        else
            out[:, :, k] = w[1] .* C[:, :, i] .+ w[2] .* C[:, :, i+1] .+
                           w[3] .* C[:, :, i+2] .+ w[4] .* C[:, :, i+3]
        end
    end
    out
end

function unwrap(p)
    q = copy(p)
    for i in 2:length(q)
        d = q[i] - q[i-1]
        q[i] -= 2π * round(d / 2π)
    end
    q
end

# jackknife over runs: f applied to the mean of all runs but one
function jack(f, Cs)
    n = length(Cs)
    tot = sum(Cs)
    vals = [f((tot - Cs[i]) / (n - 1)) for i in 1:n]
    m = sum(vals) / n
    (f(tot / n), sqrt((n - 1) / n * sum(abs2, vals .- m)))
end

# the commit of a run, from its record <base>.toml ("?" without one)
function run_commit(f)
    tf = replace(f, r"\.h5$" => ".toml")
    isfile(tf) || return "?"
    t = TOML.parsefile(tf)
    c = get(get(t, "provenance", Dict()), "commit", nothing)
    c === nothing && (c = get(get(get(t, "config", Dict()), "output", Dict()), "commit", "?"))
    return string(c)
end

# One run set: the runs of the directories dirs (under DIR) pooled; the correlators at the
# three smallest k along x and along y; the state (measured), the viscosity and the equation
# of state read from the runs.  nothing if no complete run.  strict: the equation of state
# must be that of the sets loaded before (boost_analysis.jl, one group per figure).
function load_set(run, dirs, v, col, DIR; strict=true)
    fs = vcat([files(joinpath(DIR, d)) for d in dirs]...)
    isempty(fs) && return nothing
    rs = [read_equilibrium(f) for f in fs]
    minrec = parse(Int, get(ENV, "CL_MINREC", "1000"))   # the fewest records a run must have
    keep = [r.rec.energies && length(r.rec.t) > minrec && get(r.meta, :complete, true)
            for r in rs]
    rs = rs[keep]
    fs = fs[keep]                    # complete runs only (not checkpoints of runs in progress)
    isempty(rs) && return nothing
    m = rs[1].meta
    set_eos(get(m, :cs2, 1 / 3), get(m, :T_scale, 1.0); strict)
    ks = rs[1].rec.ks
    NV = m.N * m.V
    ipar = sort([i for i in eachindex(ks) if abs(ks[i][2]) < 1e-9 && ks[i][1] > 0];
                by=i -> ks[i][1])
    iperp = sort([i for i in eachindex(ks) if abs(ks[i][1]) < 1e-9 && ks[i][2] > 0];
                 by=i -> ks[i][2])
    C = Dict{Tuple{Symbol,Int},Any}()
    for (dir, idx) in ((:par, ipar), (:perp, iperp)),
        (j, i) in enumerate(idx[1:min(3, end)])

        per = [corr_run(r.rec, i, NV) for r in rs]
        # The runs of a set may have different time steps (the step is set at the start of
        # each run), hence different lag spacings.
        #
        # All runs go on the grid of the most common spacing; a run with another spacing is
        # correlated at every record and put on that grid by cubic interpolation.
        #
        # (Before 2026-11-26 the grid of the first run was used for all, which compressed or
        # stretched the time axis of every run with another step.)
        sp = [p[2][2] for p in per]
        Δ = argmax(x -> count(y -> abs(y - x) < 1e-9 * x, sp), sp)
        same = [abs(x - Δ) < 1e-9 * Δ for x in sp]
        if j == 1 && dir === :par && !all(same)
            println("  $run: $(count(!, same)) of $(length(rs)) runs with another lag spacing, interpolated onto Δτ = $(round(Δ, sigdigits = 4))")
        end
        for r in findall(!, same)
            Cf, τf = corr_run(rs[r].rec, i, NV; stride=1)
            nl = floor(Int, (τf[end] - τf[2]) / Δ)
            per[r] = (interp_lags(Cf, τf[2] - τf[1], (0:nl) .* Δ), collect(0:nl) .* Δ)
        end
        nl = minimum(size(p[1], 3) for p in per)
        Cs = [p[1][:, :, 1:nl] for p in per]
        C[(dir, j)] = (C=mean_(Cs), Cs=Cs, τ=collect(0:(nl - 1)) .* Δ, k=ks[i])
    end
    vreq = get(m, :boost, v)
    abs(vreq - v) < 1e-9 ||
        error("$run: SETS says v = $v, the runs were made with SR_BOOST = $vreq")
    sts = [measured_state(f) for f in fs]
    if all(!isnothing, sts) && length(sts) == length(rs)
        Trel = mean_([q.Trel for q in sts])
        vm = mean_([q.v for q in sts])
        how = join(unique(q.how for q in sts), "+")
        dT = sqrt(mean_([(q.Trel - Trel)^2 for q in sts]))
        dv = sqrt(mean_([(q.v - vm)^2 for q in sts]))
        if maximum(abs(q.vy) for q in sts) > 0.05
            @warn "$run: transverse velocity up to $(maximum(abs(q.vy) for q in sts))"
        end
    else
        Trel = m.Trel
        vm = v
        how = "set-up"
        dT = dv = NaN
    end
    ν = m.etas / Trel
    nk = minimum(length(r.KE) for r in rs)
    # entropy per particle, rest frame: S0 · vol, vol = a²√3/2 (hexagonal lattice)
    sa = srel0_of(m) * m.a^2 * sqrt(3) / 2
    out = (; v=vm, vreq, col, C, lab=run * @sprintf(", s_a=%.0f", sa), sa, Trel, ν,
                etas=m.etas,
                how, Trel_setup=m.Trel, h=m.h, n=length(rs), t=rs[1].rec.t[end],
                KE=mean_([mean_(r.KE[(nk ÷ 2):nk]) for r in rs]),
                dH=mean_([r.H[nk] for r in rs]),
                cs2=CS2R[], Tscale=TSCALER[], kernel=string(get(m, :kernel, "?")),
                commit=run_commit(fs[1]), files=fs)
    @printf("%-15s SR_BOOST=%.1f  %2d runs  t=%.0f  state (%s): T_rel=%.1f±%.1f v=%.3f±%.3f  (set-up T_rel=%.1f)  KE(fluct)/(2VwT)=%.3f  ΔH/H=%+.2e\n",
            run, vreq, length(rs), out.t, how, Trel, dT, vm, dv, m.Trel, out.KE,
            out.dH)
    return out
end
