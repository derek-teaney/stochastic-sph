# run.jl — the pieces of a run of the stochastic scheme (docs/focus_plan.tex Q14), used by
# examples/equilibrium.jl and the other drivers: the fluid at the target state, the state of
# a run (what a checkpoint holds), its records, and the Strang loop.
#
# The start is in start.jl.

# ── The fluid ────────────────────────────────────────────────────────────────
# The fluid at the target state tgt (target_state, measure.jl) on the hexagonal lattice:
# S = γ s_rel,0, M0 = w0 γ² v.
#
# The jitter of the sites is for tests (setup_ic); a production run samples the positions by
# the hmc start (docs/module_plan.tex, "The jitter").
#
# seed is the realization's; SimParams.seed is the seed of its stream :lattice (rng.jl),
# unused without jitter.
#
# Returns (params, ps, cl, cold), cold the totals of the lattice as set up (cold_totals).
function setup_fluid(tgt, eos; h, ha, L, seed)
    params, ps, cl, _ = setup_ic(h, ha, eos, (x, y) -> tgt.S, (x, y) -> tgt.M0; L,
                                 lattice=:hex, seed=stream_seed(seed, :lattice))
    cold = cold_totals(ps, params, cl, eos)
    return params, ps, cl, cold
end

# ── The state of a run ───────────────────────────────────────────────────────
# Everything a run carries from step to step: the particles and the random numbers, the
# recorders and the series, the running sums.
#
# A checkpoint is this struct, serialized (save_checkpoint, measure.jl).  A run resumes from
# it bit-identically, with the record windows (win, lqwin) and the monitor.
# The energy residual sweeps over a run (stochastic.jl, eres_sweep!): per record window the
# acceptance, the guard fraction, the mean and rms of ln q′/q, the largest flux ratio of an
# accepted move (zero to roundoff), the largest |ΔΣe/Σe| of a step (zero to roundoff), and the
# energy moved per particle and sweep (Σ𝓔² of the accepted moves).
struct EresRecord
    win::Vector{Float64}             # acc, guard, lq, lq², flux max, dE max, moved, steps
    series::Vector{Vector{Float64}}  # one row of 7 per record
end
EresRecord() = EresRecord(zeros(8), Vector{Float64}[])

function eres_observe!(r::EresRecord, en)
    w = r.win
    w[1] += en.acc
    w[2] += en.guard
    w[3] += en.lq[1]
    w[4] += en.lq[2]^2
    w[5] = max(w[5], en.flux)
    w[6] = max(w[6], abs(en.dE))
    w[7] += en.moved
    w[8] += 1
    return r
end

function eres_record!(r::EresRecord)
    w = r.win
    n = max(w[8], 1.0)
    push!(r.series, [w[1] / n, w[2] / n, w[3] / n, sqrt(w[4] / n), w[5], w[6], w[7] / n])
    w .= 0
    return r
end

# the series for the .h5: eres (7 × records), the rows as in eres_record!
eres_series(r::EresRecord) = (eres=isempty(r.series) ? zeros(7, 0) : reduce(hcat, r.series),)

#! format: off
mutable struct RunState
    seed            :: Int
    params          :: SimParams
    ps              :: Vector{Particle}
    cl              :: CellList2D
    rngs            :: Vector{Xoshiro}           # the particles' random numbers
    rng             :: Xoshiro                   # the sweep orders and shifts
    dotm            :: Vector{SVector{2,Float64}}
    rec             :: Recorder                  # the Fourier modes
    prec            :: ParticleRecorder          # the pair observables

    # the series, one value per record
    Ht              :: Vector{Float64}           # H/H0 − 1
    KE              :: Vector{Float64}           # the momentum fluctuations / equilibrium
    sspr            :: Vector{Float64}           # rms s_a/s̄ − 1
    Vspr            :: Vector{Float64}           # rms V_a/V̄ − 1
    acc_s           :: Vector{Float64}           # acceptances and guard fractions of the
    acc_r           :: Vector{Float64}           #   stress and residual moves, per record
    grej_s          :: Vector{Float64}           #   window
    grej_r          :: Vector{Float64}
    vmax            :: Vector{Float64}           # the largest particle speed

    opts            :: StochOptions              # the stochastic step's options (fixed)

    # with SPH_HASTINGS: mean and rms of ln q′/q of the proposals, per record window
    lqs_mean        :: Vector{Float64}
    lqs_rms         :: Vector{Float64}
    lqr_mean        :: Vector{Float64}
    lqr_rms         :: Vector{Float64}

    acc             :: Vector{Float64}           # mean acceptances (stress, residual)
    win             :: Vector{Float64}           # the sums of the record window
    lqwin           :: Vector{Float64}
    mon             :: StepMonitor
    n               :: Int                       # the steps done
    nsteps          :: Int
    dt              :: Float64
    H0              :: Float64

    # the normalization of KE, 2(N − 1) V w T: the target state's w and T
    V               :: Float64
    w               :: Float64
    T               :: Float64
    Trel            :: Float64

    wall            :: Float64                   # wall time so far (s)
    guards          :: NamedTuple
    start           :: NamedTuple                # the description of the start (record)
    ssref           :: Tuple{Float64,Float64}    # the S-scheme's reference state

    # SR_RECORD_CHAN, with hastings: the channel counters of the stochastic step
    # (color_sweep_hastings!, stochastic.jl), summed over each record window: 1:8 the stress
    # sweep, 9:16 the residual sweep (proposed 1:4, accepted 5:8 of each)
    recchan         :: Bool
    chwin           :: Vector{Float64}
    chan            :: Vector{Vector{Float64}}

    # SR_RECORD_T: the Helfand moment (G^xx, G^xy, G^yx, G^yy) accumulated step by step from
    # the fluxes with minimum-image lever arms (the ideal step: generalized_leapfrog!, hmc.jl;
    # the stochastic step: helfand_move, stochastic.jl); 1:4 the total, 5:8 the part of the
    # stress sweeps, 9:12 the part of the residual sweeps; recorded as rows 9:20 of HG
    G               :: Vector{Float64}

    # SR_RECORD_VACF: the velocity autocorrelation (vacf.jl), or nothing
    vacf            :: Union{Nothing,VacfRecorder}

    # SR_KICK_MODES: the shear modes sampled every step (kick.jl), or nothing
    kick            :: Union{Nothing,KickRecorder}

    # SR_ERES_SWEEPS > 0: the energy sweeps' window sums and series (EresRecord), or nothing
    eres            :: Union{Nothing,EresRecord}
end
#! format: on

function RunState(seed, params, ps, cl, rngs, rng; opts, rec, prec,
                  nsteps, dt, H0, V, w, T, Trel, start, recchan::Bool=false,
                  vacf::Bool=false, kick_modes::Vector{Int}=Int[])
    f() = Float64[]
    dotm = zeros(SVector{2,Float64}, params.N)
    return RunState(seed, params, ps, cl, rngs, rng, dotm, rec, prec,
                    f(), f(), f(), f(), f(), f(), f(), f(), f(),     # Ht … vmax
                    opts,
                    f(), f(), f(), f(),                              # lqs_mean … lqr_rms
                    zeros(2), zeros(4), zeros(4), StepMonitor(params.N),
                    0, nsteps, dt, H0,
                    V, w, T, Trel,
                    0.0, guards(), start, (NaN, NaN),
                    recchan && opts.hastings, zeros(16), Vector{Float64}[],
                    zeros(rec.tensor && setting("SR_RECORD_PARTS") ? 12 + HP_ROWS : 12),
                    vacf ? VacfRecorder(params.N, dt) : nothing,
                    isempty(kick_modes) ? nothing : KickRecorder(kick_modes, params.L[2]),
                    opts.nener > 0 ? EresRecord() : nothing)
end

# Save a run so that it can be resumed (resume_run, below): the step, the wall time, the
# guards and the S-scheme reference go into st, then st into the .chk.
#
# records(n, wall) writes the driver's other files at the same step (the .h5, the .toml).
function checkpoint!(chk, st::RunState, n, wall; records)
    st.n = n
    st.wall = wall
    st.guards = guards()
    st.ssref = SS_REF[]
    save_checkpoint(chk, st)
    records(n, wall)
    return nothing
end

# Resume from a checkpoint: the state, and what building SimParams does and deserializing it
# does not (the scheme's constants: split's V̄, the smoothing length of ω; the reference
# state of the S-scheme's measure form).
#
# A checkpoint of the code before the module (docs/module_plan.tex, 2026-11-28) stops in
# load_checkpoint (measure.jl).
#
# The settings now read must be those of the run (check_resume_settings, runinfo.jl; the
# record <base>.toml next to <base>.chk).
function resume_run(chk)
    st = load_checkpoint(chk)
    check_resume_settings(replace(chk, r"\.chk$" => ".toml"))
    st isa RunState || error("$chk: not the checkpoint of a run (a RunState)")
    restore_guards!(st.guards)
    # a checkpoint from before the split of G by sweep (docs/residual_plan.tex)
    length(st.G) == 4 && append!(st.G, fill(NaN, 8))
    check_split(st.params)
    check_sscheme(st.params)
    all(isfinite, st.ssref) && sscheme_reference!(st.ssref...)
    return st
end

# ── The records of a run ─────────────────────────────────────────────────────
# One record, every recn steps:
#   the Fourier modes and the pair observables, H, KE, the spreads of s_a and V_a;
#   the stochastic step since the last record: the acceptances, and the fractions rejected
#   by the guard (a state no fluid can have; for the conformal EOS exactly |v| ≥ 1);
#   with the Hastings correction, the log ratios;
#   the largest particle speed.
#
# refresh: bring the state up to date first (a run without the stochastic or the ideal
# step, where nothing else has; H needs it).
#
# KE: the fluctuation about the mean flow V_a M̄ that each particle carries, M̄ the mean
# momentum density (docs/units_plan.tex, "KE/eq with the mean flow of each particle": the
# volumes spread, so the mean momentum per particle is not the mean flow).
function record_state!(st::RunState, n, eos; recn::Int, refresh::Bool)
    (; params, ps, cl, dt, H0, V, w, T, win, lqwin) = st
    N = params.N

    if refresh
        particle_volumes!(ps, params, cl)
        update_thermodynamics!(ps, eos)
    end

    # pair separation, Bragg peak, g(r), ψ6, N_k; then the Fourier modes
    u = record!(st.prec, ps, n * dt; cl)
    # SR_RECORD_T: the stress needs v_a, p_a, V_a of the present momenta; after a stochastic
    # step they are those before it, so a copy is brought up to date (the run is untouched)
    tps = ps
    if st.rec.tensor && !refresh
        tps = deepcopy(ps)
        particle_volumes!(tps, params, cl)
        update_thermodynamics!(tps, eos)
    end
    record!(st.rec, ps, n * dt, eos; u, tps, G=st.G)
    # SR_RECORD_VIR: the xy pair virial and its split (hmc.jl, virial_split), as rows 4:7
    # of T0 (W^xy, P̄ ΣM^xy, Σ δP M^xy, ΣM^xy), at the state the stress was recorded at
    if st.rec.tensor && setting("SR_RECORD_VIR") && !isempty(st.rec.T0)
        append!(st.rec.T0[end], virial_split(tps, params, cl))
    end

    push!(st.Ht, sum(q.H for q in ps) / H0 - 1)
    if SSCHEME && isnan(st.Ht[end])
        @printf("seed %d: a particle without a state at t = %.4f (sscheme_faillog: %d)\n",
                st.seed, n * dt, length(sscheme_faillog()))
    end

    # KE: the momentum fluctuations over their equilibrium value
    ke_eq = 2 * (N - 1) * V * w * T
    Md = sum(q.m for q in ps) / sum(q.V for q in ps)
    push!(st.KE, sum((d = q.m - q.V * Md; dot(d, d)) for q in ps) / ke_eq)

    push!(st.sspr, relspread(entropy_of(q) for q in ps))
    push!(st.Vspr, relspread(q.V for q in ps))

    # the stochastic step over the record window
    push!(st.acc_s, win[1] / recn)
    push!(st.acc_r, win[2] / recn)
    push!(st.grej_s, win[3] / recn)
    push!(st.grej_r, win[4] / recn)
    win .= 0
    if st.opts.hastings
        push!(st.lqs_mean, lqwin[1] / recn)
        push!(st.lqs_rms, sqrt(lqwin[2] / recn))
        push!(st.lqr_mean, lqwin[3] / recn)
        push!(st.lqr_rms, sqrt(lqwin[4] / recn))
        lqwin .= 0
    end
    if st.recchan
        push!(st.chan, copy(st.chwin))
        st.chwin .= 0
    end
    st.eres === nothing || eres_record!(st.eres)

    push!(st.vmax, maximum(norm(q.v) for q in ps))
    observe_particles!(st.mon, ps)
end

# The series of a run, one value per record, for the .h5: the spreads of s_a and V_a, the
# acceptances and guard fractions of the stress and residual moves, and v_max.
#
# With the Hastings correction, also the mean and rms of the log ratios of the proposals
# (hast_lq_{stress,resid}_{mean,rms}).
function run_series(st::RunState)
    series = (; st.sspr, st.Vspr, st.acc_s, st.acc_r, st.grej_s, st.grej_r, st.vmax)

    if st.opts.hastings
        hastings = (hast_lq_stress_mean = st.lqs_mean, hast_lq_stress_rms = st.lqs_rms,
                    hast_lq_resid_mean  = st.lqr_mean, hast_lq_resid_rms  = st.lqr_rms)
        series = merge(series, hastings)
    end
    if st.vacf !== nothing
        series = merge(series, vacf_series(st.vacf))
    end
    if st.kick !== nothing
        series = merge(series, kick_series(st.kick))
    end
    if st.eres !== nothing
        series = merge(series, eres_series(st.eres))
    end
    if st.recchan
        series = merge(series, (hast_chan = isempty(st.chan) ? zeros(16, 0) :
                                            reduce(hcat, st.chan),))
    end

    return series
end

# The .h5 of a run (write_equilibrium_h5, measure.jl): meta (the driver's metadata, the
# attributes), the Fourier modes, H, KE, the pair observables and run_series.
function write_run_h5(path, st::RunState, meta)
    write_equilibrium_h5(path, meta, st.rec, st.Ht, st.KE; prec=st.prec,
                         extra=run_series(st))
end

# ── The Strang loop ──────────────────────────────────────────────────────────
# S(Δt/2) [L(Δt) S(Δt)]… L(Δt) S(Δt/2): one stochastic step of length Δt between consecutive
# leapfrogs.  The first half step is the caller's, after the start.
#
# From step st.n + 1 to st.nsteps:
#   the ideal step (unless noham); a LeapfrogFailure goes to failed(err, n) (hmc.jl,
#   docs/focus_plan.tex Q11);
#   the stochastic step with the options st.opts (if visc), its acceptances summed into
#   st.acc, st.win, st.lqwin and the monitor;
#   record(st, n) every recn steps;
#   after(st, n) after each step: :stop ends the loop (returns :stopped).
# the wall time spent in the stochastic step by this process (seconds; for the cost against
# SR_RESID_SWEEPS, docs/residual_plan.tex)
const STOCH_WALL = Ref(0.0)
stoch_wall() = STOCH_WALL[]

function strang_loop!(st::RunState, eos; visc::Bool, noham::Bool, recn::Int, record, after,
                      failed)
    (; params, ps, cl, rngs, rng, dotm, nsteps, dt, acc, win, lqwin, mon, opts) = st
    hast = visc && opts.hastings
    cache = StochCache()
    hg = st.rec.tensor ? view(st.G, 1:4) : nothing

    # SR_RECORD_PARTS: the parts of the moment after the 12 rows of G (hmc.jl, HP_ROWS)
    hp = length(st.G) > 12 ? view(st.G, 13:(12 + HP_ROWS)) : nothing

    for n in (st.n + 1):nsteps
        if !noham
            try
                leapfrog_step!(ps, params, cl, dt, eos, dotm; hg, hp)
            catch err
                err isa LeapfrogFailure || rethrow()
                failed(err, n)
            end

            # SR_RECORD_VACF: after the ideal step, whose last refresh leaves v_a up to date
            st.vacf === nothing || vacf_step!(st.vacf, ps, params, cl, n)
        end

        if visc
            dt_stoch = n == nsteps ? dt / 2 : dt          # the last one is a half step
            t0 = time_ns()
            a = stochastic_step!(ps, params, cl, dt_stoch, eos, opts; rng, rngs,
                                 flip=isodd(n), cache, step=n)
            STOCH_WALL[] += (time_ns() - t0) / 1e9
            acc .+= (a.stress, a.resid) ./ nsteps
            if hg !== nothing
                hg .+= a.hg
                st.G[5:8] .+= a.hg_stress
                st.G[9:12] .+= a.hg_resid
                hp === nothing || (hp[17:20] .+= a.hg)
            end
            win .+= (a.stress, a.resid, a.gstress, a.gresid)
            if hast
                lqwin .+= (a.lq_stress[1], a.lq_stress[2]^2, a.lq_resid[1], a.lq_resid[2]^2)
                if st.recchan
                    st.chwin[1:8] .+= a.chan_stress
                    st.chwin[9:16] .+= a.chan_resid
                end
            end
            observe_step!(mon, a)
            st.eres === nothing || eres_observe!(st.eres, a.ener)
        end

        st.kick === nothing || kick_sample!(st.kick, ps, n * dt)
        n % recn == 0 && record(st, n)
        after(st, n) === :stop && return :stopped
    end

    return :done
end
