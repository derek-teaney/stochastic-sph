# run.jl — the pieces of a run of the stochastic scheme (docs/focus_plan.tex Q14), used by examples/equilibrium.jl and the other
# drivers: the fluid at the target state, the start, the state of a run (what a checkpoint holds), and the Strang loop.

# ── The fluid ────────────────────────────────────────────────────────────────
# The fluid at the target state tgt (target_state, measure.jl) on the hexagonal lattice: S = γ s_rel,0, M0 = w0 γ² v.
# (The jitter of the sites is for tests, setup_ic; a production run samples the positions by the hmc start: docs/module_plan.tex,
# "The jitter".)  seed is the realization's; SimParams.seed is the seed of its stream :lattice (rng.jl), unused without jitter.
#
# Returns (params, ps, cl, cold), cold the totals of the lattice as set up (cold_totals).
function setup_fluid(tgt, eos; h, ha, L, seed)
    params, ps, cl, _ = setup_ic(h, ha, eos, (x, y) -> tgt.S, (x, y) -> tgt.M0; L, lattice = :hex, seed = stream_seed(seed, :lattice))
    cold = cold_totals(ps, params, cl, eos)
    return params, ps, cl, cold
end

# ── The start ────────────────────────────────────────────────────────────────
# SR_START (docs/focus_plan.tex Q9): three starts at the target state tgt (target_state, measure.jl), each with its own random
# stream of the realization's seed (rng.jl).  Each returns the description of the start, for the run record.
#
# cold: the lattice as set up, no fluctuations; the run thermalizes.  For demonstrations.
function cold_start!(ps, params, cl, eos)
    update_state!(ps, params, cl, eos)
    return (type = "cold", what = "the state as set up (uniform, at rest), no fluctuations; the run thermalizes")
end

# hot: (e_a, m_a) drawn at the target's β^μ (stream :hot), then shifted so that the totals are the cold ones (E, P): cold and hot
# are on the same shell and must reach the same equilibrium.  For demonstrations.
function hot_start!(ps, params, cl, eos, tgt, cold; rng)
    r = equilibrium_init!(ps, params, cl, eos; rng, exact_totals = true, β0 = tgt.β0, β = tgt.β, E = cold.E, M = cold.P)
    acc = r.acc isa AbstractArray ? sum(r.acc) / length(r.acc) : r.acc
    return (type = "hot", what = "equilibrium draw of (e_a, m_a) at the requested beta^mu, totals shifted to the cold ones exactly",
            T0 = r.T, v0 = collect(r.v), E_total = r.E, M_total = collect(r.M), exact_totals = true, nmh = 30,
            mh_acceptance = acc)
end

# hmc: the draw at the target's β^μ (stream :hmc_draw), then hybrid Monte Carlo (hmc_equilibrate!, hmc.jl; stream :hmc_chain) with
# the settings hmc = (n, tau, dtfac, taujit); tau = 0 is √3 L (L/c_s at c_s² = 1/3).  For production.
function hmc_start!(ps, params, cl, eos, tgt; seed, L, hmc, label = "")
    equilibrium_init!(ps, params, cl, eos; rng = rng_stream(seed, :hmc_draw), β0 = tgt.β0, β = tgt.β)
    tg = HMCTarget(tgt.β0, tgt.β, params.vol, eos)
    dtH = hmc.dtfac * compute_dt(ps, params, eos; mode = :ideal)
    nH = max(1, round(Int, (hmc.tau > 0 ? hmc.tau : L * sqrt(3)) / dtH))
    th = time()
    acch = hmc_equilibrate!(ps, params, cl, eos, tg, rng_stream(seed, :hmc_chain); nupdates = hmc.n, nsteps = nH, dt = dtH,
                            taujit = hmc.taujit)
    @printf("%s: hybrid Monte Carlo, %d updates of %d steps (τ = %.3g), acceptance %.2f, %.0f s\n",
            label, hmc.n, nH, nH * dtH, acch, time() - th)
    return (type = "hmc", what = "equilibrium draw, then hybrid Monte Carlo at the requested beta^mu",
            hmc_updates = hmc.n, hmc_steps = nH, hmc_taujit = hmc.taujit, hmc_dt = dtH, hmc_tau = nH * dtH, hmc_acceptance = acch)
end

# The start a run asks for (cold: the lattice totals of setup_fluid; L and hmc: the hmc start only).  The retired names eq and
# thermal stop with a message.
function start_run!(ps, params, cl, eos, tgt, cold, start::Symbol; seed, L = nothing, hmc = nothing, label = "")
    if start === :cold
        return cold_start!(ps, params, cl, eos)
    elseif start === :hot
        return hot_start!(ps, params, cl, eos, tgt, cold; rng = rng_stream(seed, :hot))
    elseif start === :hmc
        return hmc_start!(ps, params, cl, eos, tgt; seed, L, hmc, label)
    elseif start in (:eq, :thermal)
        error("SR_START=$start was removed on 2026-11-27 (docs/focus_plan.tex, Q9): use cold, hot or hmc " *
              "(hot is the former eq at the requested state; tag pre-prune)")
    else
        error("unknown start $start (use cold, hot or hmc)")
    end
end

# The streams a start uses, after those of every run (the record lists them: the seed of each).
start_streams(start::Symbol) = (:particles, :sweeps, :lattice, (start === :hot ? (:hot,) : start === :hmc ? (:hmc_draw, :hmc_chain) : ())...)

# ── The state of a run ───────────────────────────────────────────────────────
# Everything a run carries from step to step: the particles and the random numbers, the recorders and the series, the running
# sums.  A checkpoint is this struct, serialized (save_checkpoint, measure.jl); a run resumes from it bit-identically, with the
# record windows (win, lqwin) and the monitor.
mutable struct RunState
    seed   :: Int
    params :: SimParams
    ps     :: Vector{Particle}
    cl     :: CellList2D
    rngs   :: Vector{Xoshiro}                 # the particles' random numbers
    rng    :: Xoshiro                         # the sweep orders and shifts
    dotm   :: Vector{SVector{2,Float64}}
    rec    :: Recorder                        # the Fourier modes
    prec   :: ParticleRecorder                # the pair observables
    Ht     :: Vector{Float64}                 # H/H0 − 1 at the records
    KE     :: Vector{Float64}                 # the momentum fluctuations / their equilibrium value
    sspr   :: Vector{Float64}                 # rms s_a/s̄ − 1
    Vspr   :: Vector{Float64}                 # rms V_a/V̄ − 1
    acc_s  :: Vector{Float64}                 # per record window: acceptances and guard fractions of the stress and residual moves
    acc_r  :: Vector{Float64}
    grej_s :: Vector{Float64}
    grej_r :: Vector{Float64}
    vmax   :: Vector{Float64}                 # the largest particle speed
    opts   :: StochOptions                    # the options of the stochastic step, fixed for the run (saved with the checkpoint)
    lqs_mean :: Vector{Float64}               # with SPH_HASTINGS: mean and rms of ln q′/q of the proposals, per record window
    lqs_rms  :: Vector{Float64}
    lqr_mean :: Vector{Float64}
    lqr_rms  :: Vector{Float64}
    acc    :: Vector{Float64}                 # the mean acceptances (stress, residual) over the run
    win    :: Vector{Float64}                 # the sums of the record window in progress
    lqwin  :: Vector{Float64}
    mon    :: StepMonitor
    n      :: Int                             # the steps done
    nsteps :: Int
    dt     :: Float64
    H0     :: Float64
    V      :: Float64                         # the normalization of KE, 2(N − 1) V w T: the target state's w, T
    w      :: Float64
    T      :: Float64
    Trel   :: Float64
    wall   :: Float64                         # wall time so far (s)
    guards :: NamedTuple
    start  :: NamedTuple                      # the description of the start (the run record's [start])
    ssref  :: Tuple{Float64,Float64}          # the reference state of the S-scheme's measure form
end
function RunState(seed, params, ps, cl, rngs, rng; opts, rec, prec, nsteps, dt, H0, V, w, T, Trel, start)
    f() = Float64[]
    return RunState(seed, params, ps, cl, rngs, rng, zeros(SVector{2,Float64}, params.N), rec, prec, f(), f(), f(), f(),
                    f(), f(), f(), f(), f(), opts, f(), f(), f(), f(), zeros(2), zeros(4), zeros(4), StepMonitor(params.N),
                    0, nsteps, dt, H0, V, w, T, Trel, 0.0, guards(), start, (NaN, NaN))
end

# Resume from a checkpoint: the state, and what building SimParams does and deserializing it does not (the scheme's constants:
# split's V̄, the smoothing length of ω; the reference state of the S-scheme's measure form).
#
# A checkpoint of the code before the module (docs/module_plan.tex, 2026-11-28) stops in load_checkpoint (measure.jl).
#
# The settings now read must be those of the run (check_resume_settings, runinfo.jl; the record <base>.toml next to <base>.chk).
function resume_run(chk)
    st = load_checkpoint(chk)
    check_resume_settings(replace(chk, r"\.chk$" => ".toml"))
    st isa RunState || error("$chk: not the checkpoint of a run (a RunState)")
    restore_guards!(st.guards)
    check_split(st.params);  check_sscheme(st.params)
    all(isfinite, st.ssref) && sscheme_reference!(st.ssref...)
    return st
end

# ── The records of a run ─────────────────────────────────────────────────────
# One record (every recn steps): the Fourier modes and the pair observables, H, KE, the spreads of s_a and V_a, and the stochastic step
# since the last record (the acceptances and the fractions rejected by the guard — a state no fluid can have, for the conformal EOS
# exactly |v| ≥ 1 — and with the Hastings correction the log ratios); the largest particle speed.
#   refresh  bring the state up to date first (a run without the stochastic or the ideal step: H below needs it);
#   unequal  the volumes differ (the hmc start): KE is the fluctuation about the mean flow V_a M̄ of each particle, M̄ the mean
#            momentum density; otherwise about the mean momentum per particle.
function record_state!(st::RunState, n, eos; recn::Int, refresh::Bool, unequal::Bool)
    (; params, ps, cl, dt, H0, V, w, T, win, lqwin) = st;  N = params.N
    refresh && (particle_volumes!(ps, params, cl);  update_thermodynamics!(ps, eos))
    u = record!(st.prec, ps, n * dt; cl)                          # pair separation, Bragg peak, g(r), ψ6, N_k
    record!(st.rec, ps, n * dt, eos; u)                            # Fourier modes, direct sums (unwrapped u)
    push!(st.Ht, sum(q.H for q in ps) / H0 - 1)                    # the state is current
    SSCHEME && isnan(st.Ht[end]) &&
        @printf("seed %d: a particle without a state at t = %.4f (sscheme_faillog: %d)\n", st.seed, n * dt, length(sscheme_faillog()))
    if unequal
        Md = sum(q.m for q in ps) / sum(q.V for q in ps)
        push!(st.KE, sum((d = q.m - q.V * Md;  dot(d, d)) for q in ps) / (2 * (N - 1) * V * w * T))
    else
        mbar = sum(q.m for q in ps) / N
        push!(st.KE, sum(dot(q.m - mbar, q.m - mbar) for q in ps) / (2 * (N - 1) * V * w * T))
    end
    push!(st.sspr, relspread(entropy_of(q) for q in ps))           # rms s_a/s̄ − 1
    push!(st.Vspr, relspread(q.V for q in ps))                     # rms V_a/V̄ − 1
    push!(st.acc_s, win[1] / recn);  push!(st.acc_r, win[2] / recn)
    push!(st.grej_s, win[3] / recn);  push!(st.grej_r, win[4] / recn);  win .= 0
    if st.opts.hastings
        push!(st.lqs_mean, lqwin[1] / recn);  push!(st.lqs_rms, sqrt(lqwin[2] / recn))
        push!(st.lqr_mean, lqwin[3] / recn);  push!(st.lqr_rms, sqrt(lqwin[4] / recn));  lqwin .= 0
    end
    push!(st.vmax, maximum(norm(q.v) for q in ps))
    observe_particles!(st.mon, ps)
end

# The series of a run, one value per record: the spreads, the acceptances and guard fractions of the stress and residual moves,
# v_max, and with the Hastings correction the mean and rms of the log ratios (hast_lq_{stress,resid}_{mean,rms}).
run_series(st::RunState) = merge((; st.sspr, st.Vspr, st.acc_s, st.acc_r, st.grej_s, st.grej_r, st.vmax),
                                 st.opts.hastings ? (hast_lq_stress_mean = st.lqs_mean, hast_lq_stress_rms = st.lqs_rms,
                                                     hast_lq_resid_mean = st.lqr_mean, hast_lq_resid_rms = st.lqr_rms) : (;))

# The .h5 of a run (write_equilibrium_h5, measure.jl): meta (the driver's metadata, the attributes), the Fourier modes, H, KE, the
# pair observables and run_series.
write_run_h5(path, st::RunState, meta) =
    write_equilibrium_h5(path, meta, st.rec, st.Ht, st.KE; prec = st.prec, extra = run_series(st))

# ── The Strang loop ──────────────────────────────────────────────────────────
# S(Δt/2) [L(Δt) S(Δt)]… L(Δt) S(Δt/2): one stochastic step of length Δt between consecutive leapfrogs (the first half step is the
# caller's, after the start).  From step st.n + 1 to st.nsteps:
#   the ideal step (unless noham); a LeapfrogFailure goes to failed(err, n) (hmc.jl, docs/focus_plan.tex Q11);
#   the stochastic step with the options st.opts (unless visc is false), its acceptances summed into st.acc, st.win, st.lqwin and the monitor;
#   record(st, n) every recn steps;  after(st, n) after each step: :stop ends the loop (returns :stopped).
function strang_loop!(st::RunState, eos; visc::Bool, noham::Bool, recn::Int, record, after, failed)
    (; params, ps, cl, rngs, rng, dotm, nsteps, dt, acc, win, lqwin, mon, opts) = st
    hast = visc && opts.hastings;  cache = StochCache()
    for n in st.n+1:nsteps
        if !noham
            try
                leapfrog_step!(ps, params, cl, dt, eos, dotm)
            catch err
                err isa LeapfrogFailure || rethrow()
                failed(err, n)
            end
        end
        if visc
            a = stochastic_step!(ps, params, cl, n == nsteps ? dt / 2 : dt, eos, opts; rng, rngs, flip=isodd(n), cache)
            acc .+= (a.stress, a.resid) ./ nsteps
            win .+= (a.stress, a.resid, a.gstress, a.gresid)
            hast && (lqwin .+= (a.lq_stress[1], a.lq_stress[2]^2, a.lq_resid[1], a.lq_resid[2]^2))
            observe_step!(mon, a)
        end
        n % recn == 0 && record(st, n)
        after(st, n) === :stop && return :stopped
    end
    return :done
end
