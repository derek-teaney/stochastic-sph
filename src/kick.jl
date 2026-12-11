# The shear kick and the step strain (docs/vacf_plan.tex, sec:kick).
#
# With SR_KICK_MODES = "n1,n2,…" the run samples, every step, the shear modes along y
#     S_n(t) = Σ_a m_{x,a} sin(q_n y_a),   C_n(t) = Σ_a m_{x,a} cos(q_n y_a),   q_n = 2πn/L_y.
# At the start of a new run (after the hybrid Monte Carlo start, before the first step) it
# applies, once,
#     the kick (SR_KICK = ε):         m_a → m_a + ε w_aV_a sin(q_n y_a) x̂   for each n,
#     the step strain (SR_STRAIN = γ): x_a → x_a + (γ/q_n) sin(q_n y_a) x̂   for each n,
# with w_aV_a = (e_a + p_a) V_a the enthalpy of the particle.  The net momentum the kick adds
# is taken out evenly; the volumes and the thermodynamics are refreshed.  Neither draws a
# random number, so a run with the same seed and SR_KICK = SR_STRAIN = 0 is the twin: the
# same random streams, the signal the difference of the two runs' S_n.

mutable struct KickRecorder
    modes :: Vector{Int}
    q     :: Vector{Float64}
    t     :: Vector{Float64}
    S     :: Vector{Vector{Float64}}    # per sample, one value per mode
    C     :: Vector{Vector{Float64}}
end

function KickRecorder(modes, Ly)
    q = 2π .* modes ./ Ly
    return KickRecorder(collect(modes), q, Float64[], Vector{Float64}[], Vector{Float64}[])
end

# the modes of SR_KICK_MODES ("" = none)
function kick_modes()
    s = strip(setting("SR_KICK_MODES", ""))
    isempty(s) && return Int[]
    return [parse(Int, strip(x)) for x in split(s, ",")]
end

function kick_sample!(kr::KickRecorder, ps, t)
    S = zeros(length(kr.q))
    C = zeros(length(kr.q))
    for (i, q) in enumerate(kr.q)
        for pa in ps
            S[i] += pa.m[1] * sin(q * pa.x[2])
            C[i] += pa.m[1] * cos(q * pa.x[2])
        end
    end
    push!(kr.t, t)
    push!(kr.S, S)
    push!(kr.C, C)
    return kr
end

# the kick and the strain, once, at the start of a new run
function apply_kick!(ps, params, cl, eos, kr::KickRecorder; eps::Float64, strain::Float64)
    eps == 0 && strain == 0 && return nothing
    N = length(ps)

    if eps != 0
        dm = [sum(eps * (pa.e + pa.p) * pa.V * sin(q * pa.x[2]) for q in kr.q) for pa in ps]
        dm .-= sum(dm) / N
        for (pa, d) in zip(ps, dm)
            pa.m += SVector(d, 0.0)
        end
    end

    if strain != 0
        for pa in ps
            dx = sum((strain / q) * sin(q * pa.x[2]) for q in kr.q)
            pa.x += SVector(dx, 0.0)
        end
        wrap_positions!(ps, params.L)
    end

    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return nothing
end

# the datasets of the .h5
function kick_series(kr::KickRecorder)
    mat(v) = isempty(v) ? zeros(length(kr.q), 0) : reduce(hcat, v)
    return (kick_modes=kr.modes, kick_q=kr.q, kick_t=kr.t, kick_S=mat(kr.S), kick_C=mat(kr.C))
end
