# equilibrium.jl — equilibrium runs of the stochastic scheme, for correlators
# (docs/plan.tex).
#
# A uniform 2D fluid at rest or moving along x, started in equilibrium (SR_START), evolved
# with the ideal step (the generalized leapfrog) and the stochastic viscous step, recording
# the Fourier modes M_k, S_k (and E_k) and the pair observables.
#
# Time stepping (Strang, merged; src/run.jl strang_loop!):
# S(Δt/2) [L(Δt) S(Δt)]… L(Δt) S(Δt/2), one stochastic step of length Δt between
# consecutive leapfrogs.
#
# Run:  julia -t auto --project examples/equilibrium.jl L h/a t_end nreal [rec_every] [tag]
#   → <SR_OUTDIR>/equilibrium_<tag>_r<seed>.h5 (write_equilibrium_h5, src/measure.jl;
#     read_equilibrium loads it) and the run record equilibrium_<tag>_r<seed>.toml
#     (src/runinfo.jl).  SR_OUTDIR defaults to the current directory.
#
# A run that stops early resumes from equilibrium_<tag>_r<seed>.chk (the RunState,
# src/run.jl), written every SR_CHECKPOINT_MIN minutes: a task that hit its time limit is
# simply resubmitted.
#
# The inputs (RunConfig, below) are the command-line arguments and the settings of
# src/settings.jl (`julia src/settings.jl --list`).
using StaticArrays, LinearAlgebra, Printf, Random, Serialization
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: box_wavevectors, compute_dt, cs2,
                 default_phys_dim, eta_by_s, g_eff, guards, monitor_summary,
                 noise_lambda, noise_ratio, print_numbers, run_fluid, run_numbers,
                 particle_volumes!, ParticleRecorder, print_summary, record_state!,
                 Recorder, report, reset_guards!,
                 reset_sscheme_counts!, resume_run, checkpoint!, rng_stream, rng_streams,
                 RunState, setting, setup_fluid,
                 sscheme_counts, sscheme_faillog, start_run!, start_streams, start_key,
                 save_start_state, start_file,
                 stochastic_step!, StochOptions, strang_loop!,
                 stream_list, target_state, update_thermodynamics!, write_record,
                 write_run_h5, zeta_by_s
using .StochSPH: SSCHEME, SS_FORM, STOCH_WALL, stoch_wall    # internals (docs/module_plan.tex)
using .StochSPH: kick_modes, apply_kick!, kick_sample!          # internals (src/kick.jl)

# ── The inputs ───────────────────────────────────────────────────────────────
# Every input of a run, read once, in groups; printed at the start and written to the run
# record ([config]).
#
# physics   the temperature, as SR_TRELH = T_rel,0 h or SR_SREL0HD = s_rel,0 h^d (default
#           2500), the speed v (SR_BOOST) along x and γ, η/s (SR_ETABYS, default
#           sqrt(0.5)·0.35), ζ/s (SR_ZETABYS), σ (SR_EOS_SIGMA), c_s² (SR_CS2; 0: the
#           conformal fluid of d = 2) and its scale Λh (SR_EOS_LAMBDAH), the kernel scale h
#           (SR_H).  src/sph.jl run_fluid; docs/inputs_plan.tex.
#           The lab entropy density is S = γ s_rel,0, the momentum density M0 = w0 γ² v
#           (target_state).
#
# numerics  the box L and h/a (arguments), Δt / default (SR_DTFAC), t_end, the record
#           interval (steps), the largest kh recorded (SR_KHMAX), the energy modes E_k
#           (SR_RECORD_E; always in motion), the kernel (SPH_KERNEL).
#           SR_RECORD_T: the stress T^ij_k and the Helfand moments (src/measure.jl,
#           record_tensor!); SR_RECORD_CHAN: the channel counters of the stochastic step
#           (src/stochastic.jl, color_sweep_hastings!).
#           SR_RECORD_VACF: the velocity autocorrelation of the particles (src/vacf.jl;
#           .h5 vacf_*, its wall time in the record as vacf_wall_s).
#           SR_KICK_MODES, SR_KICK, SR_STRAIN: the shear kick or the step strain at the start
#           of a new run, and its modes sampled every step (src/kick.jl; .h5 kick_*).
#
# start     SR_START: cold | hot | hmc (default), at target_state(s_rel,0, v)
#           (src/measure.jl, src/run.jl start_run!):
#             cold  the lattice as set up, no fluctuations; the run thermalizes.
#                   For demonstrations.
#             hot   the lattice, (e_a, m_a) drawn at the target's β^μ and shifted to the
#                   totals of the cold start.  For demonstrations: cold and hot are on the
#                   same shell.
#             hmc   the draw, then hybrid Monte Carlo at the target's β^μ: SR_HMC_N updates
#                   (default 200) of trajectories of length up to SR_HMC_TAU (0: L/c_s),
#                   δt = SR_HMC_DTFAC times the acoustic step, a random fraction
#                   SR_HMC_TAUJIT of the length (default 0.5: a fixed length equal to a
#                   period of a box sound mode freezes that mode).  No redraw, no shift: the
#                   totals are those of the sample (canonical at the target).
#                   For production.
#
# output    SR_OUTDIR, SR_CHECKPOINT_MIN, the seeds
#           SR_SEEDOFFSET + SR_SEED0·SR_SEEDSTRIDE + (1…nreal), the commit.
#
# tests     SR_NOVISC (no stochastic step), SR_NOHAM (no ideal step: positions frozen),
#           SR_STOP_AFTER (stop after that step, after a checkpoint).
struct RunConfig
    args::NamedTuple
    physics::NamedTuple
    numerics::NamedTuple
    start::NamedTuple
    output::NamedTuple
    tests::NamedTuple
end
# The fluid of the run from its settings (src/sph.jl run_fluid): (eos, srel0, Trel0).  The
# default η/s is the expression, the same floating-point number as before (η̂ = 0.35 at
# c_s² = 1/2).
function run_fluid_settings()
    cs2in = setting("SR_CS2", 0.0)
    return run_fluid(; d=default_phys_dim(), h=setting("SR_H"),
                     cs2=cs2in > 0 ? cs2in : nothing,
                     η_by_s=setting("SR_ETABYS", sqrt(0.5) * 0.35),
                     ζ_by_s=setting("SR_ZETABYS"))
end

function RunConfig(argv)
    args = (L=parse(Float64, argv[1]), ha=parse(Float64, argv[2]),
            t_end=parse(Float64, argv[3]), nreal=parse(Int, argv[4]),
            rec_every=length(argv) > 4 ? parse(Int, argv[5]) : 2,
            tag=length(argv) > 5 ? argv[6] : "L$(argv[1])_ha$(argv[2])", argv=collect(argv))

    boost = setting("SR_BOOST")
    fl = run_fluid_settings()
    physics = (srel0=fl.srel0, Trel0=fl.Trel0, boost=boost, gamma=1 / sqrt(1 - boost^2),
               etas=eta_by_s(fl.eos), zetas=zeta_by_s(fl.eos), cs2=setting("SR_CS2", 0.0),
               sigma=fl.eos.σ, h=setting("SR_H"))

    numerics = (dtfac=setting("SR_DTFAC"), khmax=setting("SR_KHMAX", 1.5),
                record_E=setting("SR_RECORD_E") || boost != 0,
                record_T=setting("SR_RECORD_T"), record_chan=setting("SR_RECORD_CHAN"),
                record_vacf=setting("SR_RECORD_VACF"),
                kick_modes=kick_modes(), kick=setting("SR_KICK"), strain=setting("SR_STRAIN"),
                kernel=setting("SPH_KERNEL"))

    st = setting("SR_START", :hmc)
    if st in (:eq, :thermal)
        error("SR_START=$st was removed on 2026-11-27 (docs/focus_plan.tex, Q9): use cold, hot or hmc " *
              "(hot is the former SR_POSITIONS=lattice SR_START=eq; tag pre-prune)")
    end
    hmc = if st === :hmc
        (n=setting("SR_HMC_N"), tau=setting("SR_HMC_TAU"),
         dtfac=setting("SR_HMC_DTFAC", 0.35), taujit=setting("SR_HMC_TAUJIT", 0.5))
    else
        nothing
    end
    # SR_START=file: the saved states of the same fluid (src/start.jl, file_start!)
    sdir = st === :file ? setting("SR_START_DIR") : nothing
    st === :file && (sdir === nothing || !isdir(sdir)) &&
        error("SR_START=file needs SR_START_DIR, a directory of saved states (got $sdir)")
    start = (start=st, hmc=hmc, dir=sdir, save=setting("SR_START_SAVE"))

    # the output directory: SR_OUTDIR, or the current directory (absolute, for the record)
    out = abspath(setting("SR_OUTDIR", pwd()))
    mkpath(out)
    commit = try
        c = readchomp(`git -C $(@__DIR__) rev-parse --short HEAD`)
        success(`git -C $(@__DIR__) diff --quiet HEAD`) ? c : c * "+dirty"
    catch
        "unknown"
    end
    output = (outdir=out, checkpoint_min=setting("SR_CHECKPOINT_MIN"),
              seed0=setting("SR_SEED0", 0), stride=setting("SR_SEEDSTRIDE"),
              seedoffset=setting("SR_SEEDOFFSET"), commit=commit)

    tests = (novisc=setting("SR_NOVISC"), noham=setting("SR_NOHAM"),
             stop_after=setting("SR_STOP_AFTER"))
    return RunConfig(args, physics, numerics, start, output, tests)
end
const CFG = RunConfig(ARGS)

function print_config(c::RunConfig)
    for g in (:args, :physics, :numerics, :start, :output, :tests)
        t = getfield(c, g)
        println(rpad("config $g:", 18),
                join(("$k = $(v isa NamedTuple ? repr(v) : v)"
                      for (k, v) in pairs(t) if k !== :argv), ", "))
    end
end
print_config(CFG)
const P = CFG.physics
const NU = CFG.numerics
const A = CFG.args
const TESTS = CFG.tests

# ── The records ──────────────────────────────────────────────────────────────
# the metadata of the .h5 (its attributes; the keys the analysis scripts read)
function run_meta(st::RunState, n, wall, complete, eos)
    params = st.params
    (L=params.L, h=params.h, a=params.a, ha=A.ha, N=params.N, dt=st.dt, nsteps=st.nsteps,
     nsteps_done=n, complete=complete,
     etas=eta_by_s(eos), zetas=zeta_by_s(eos),
     srel0=P.srel0, srel0hd=P.srel0 * params.h^eos.d, trelh=P.Trel0 * params.h,
     sigma=eos.σ, geff=g_eff(eos), lambda=noise_lambda(eos), ell_over_ellS=noise_ratio(eos), V=st.V, w=st.w, T=st.T, Trel=st.Trel, cs2=cs2(eos),
     phys_dim=params.phys_dim,
     T_scale=eos.T_scale, seed=st.seed,
     acc=st.acc .* (st.nsteps / max(n, 1)), guards=guards(), wall=wall,
     rec_every=A.rec_every, khmax=NU.khmax,
     monitor=monitor_summary(st.mon),
     boost=P.boost, gamma=P.gamma, record_E=NU.record_E,
     tag=A.tag, start=string(CFG.start.start), novisc=TESTS.novisc, dtfac=NU.dtfac,
     noham=TESTS.noham, kernel=NU.kernel, hamiltonian="energy", volume="number",
     commit=CFG.output.commit,
     julia=string(VERSION), threads=Threads.nthreads())
end

# The run record <base>.toml (src/runinfo.jl): written at the start, at each checkpoint and
# at the end (when [outcome] changes).
function runinfo(base, st::RunState, eos, n, wall, complete; failure=NamedTuple())
    nk = length(st.KE)
    h2 = nk ÷ 2 + 1
    res = if nk == 0
        NamedTuple()
    else
        (t_reached=n * st.dt, KE_over_eq=sum(st.KE[h2:nk]) / (nk - h2 + 1),
         dH_over_H=st.Ht[end])
    end

    write_record(base;
                 run=(driver="equilibrium.jl", tag=A.tag, seed=st.seed, args=A.argv),
                 config=(physics=P, numerics=NU, start=CFG.start, output=CFG.output,
                         tests=TESTS),
                 params=st.params, eos, opts=TESTS.novisc ? nothing : st.opts,
                 driver=(L=A.L, h_over_a=A.ha, t_end=A.t_end, nreal=A.nreal,
                         rec_every=A.rec_every, khmax=NU.khmax,
                         srel0=P.srel0, boost=P.boost, gamma=P.gamma, record_E=NU.record_E,
                         s_a=P.gamma * P.srel0 * st.params.vol,
                         srel0_over_sLambda=P.srel0 / eos.sΛ,
                         dv=1 / sqrt(P.srel0 * st.params.vol), dt=st.dt, dt_mode="viscous",
                         dt_factor=0.5 * NU.dtfac,
                         nsteps=st.nsteps),
                 start=st.start,
                 numbers=run_numbers(st.params, eos; srel0=P.srel0, Trel0=P.Trel0, v=P.boost,
                                     stochastic=!TESTS.novisc, dt=st.dt),
                 outcome=merge((steps_done=n, complete=complete, wall_s=wall,
                                stoch_wall_s=stoch_wall(),
                                vacf_wall_s=st.vacf === nothing ? 0.0 : st.vacf.wall),
                          failure, res,
                               (monitor=monitor_summary(st.mon), guards=guards())))
end

# the .h5 of the run (src/run.jl write_run_h5)
function write_h5(base, st, eos, n, wall, complete)
    write_run_h5(base * ".h5", st, run_meta(st, n, wall, complete, eos))
end

# A step of the generalized leapfrog failed down to Δt/16 (src/hmc.jl, LeapfrogFailure;
# docs/focus_plan.tex Q11): the state at the start of the step and the failing particles go
# to <base>_leapfrog_fail.jls, the record is marked failed with the reason, and the run
# stops with a nonzero exit.
#
# The .chk of the last checkpoint is kept.
function leapfrog_failed(base, err, eos, st, n, wall)
    f = base * "_leapfrog_fail.jls"
    serialize(f,
              (step=n, t=(n - 1) * st.dt, dt=err.dt, reason=err.reason, x=err.x, m=err.m,
               s=err.s, bad=err.bad, seed=st.seed, params=st.params, guards=guards()))
    runinfo(base, st, eos, n - 1, wall, false;
            failure=(failed=true, reason="step $n: " * err.reason, diagnosis=basename(f)))
    @printf("seed %d: %s\nseed %d: the state at the start of step %d and the failing particles are in %s; stopping\n",
            st.seed, sprint(showerror, err), st.seed, n, f)
    flush(stdout)
    exit(1)
end

# ── A realization ────────────────────────────────────────────────────────────
# The set-up and the start: the fluid at the target state, the start, the first stochastic
# half step, the state of the run.
function new_run(seed, eos)
    label = "seed $seed"
    tgt = target_state(P.srel0, P.boost, eos)
    params, ps, cl, cold = setup_fluid(tgt, eos; h=P.h, ha=A.ha, L=A.L, seed)
    N = params.N
    rngs = rng_streams(seed, :particles, N)
    rng = rng_stream(seed, :sweeps)   # the streams of the run (src/rng.jl)

    # the normalization of KE (the momentum fluctuations, 2(N−1) V w T) and the record's
    # w, T, T_rel: the target state
    V = ps[1].V
    w = tgt.w0
    T = tgt.Trel0 / tgt.γ
    Trel = tgt.Trel0

    key = start_key(params, eos; srel0=P.srel0, boost=P.boost)
    file = CFG.start.start === :file ? start_file(CFG.start.dir, seed) : nothing
    start = start_run!(ps, params, cl, eos, tgt, cold, CFG.start.start; seed, L=A.L,
                       hmc=CFG.start.hmc, label, file, key)

    # SR_START_SAVE: the state after an hmc start, for later runs of the same fluid
    if CFG.start.save && CFG.start.start === :hmc
        save_start_state(joinpath(CFG.output.outdir, "equilibrium_$(A.tag)_r$(seed)_start.h5"),
                         ps, key, start; seed)
    end
    dt = NU.dtfac * 0.5 * compute_dt(ps, params, eos; mode=:viscous)
    nsteps = ceil(Int, A.t_end / dt)

    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    H0 = sum(q.H for q in ps)

    reset_guards!()
    SSCHEME && reset_sscheme_counts!()
    x0 = [q.x for q in ps]

    # the options of the stochastic step, fixed for the run (src/stochastic.jl)
    opts = StochOptions()
    if !TESTS.novisc
        stochastic_step!(ps, params, cl, dt / 2, eos, opts; rng, rngs)
    end

    ks = box_wavevectors(params, NU.khmax)
    # streams: every random stream of the run, with its seed
    head = (lattice="hex",
            positions=CFG.start.start in (:hmc, :file) ? string(CFG.start.start) : "lattice",
            srel0=P.srel0, boost=P.boost, gamma=P.gamma, S_lab=P.gamma * P.srel0,
            M0=[tgt.M0[1], 0.0], s_a=P.gamma * P.srel0 * params.vol,
            T_rel_uniform=Trel, w_uniform=w, T_rel_rest=tgt.Trel0, w_rest=tgt.w0,
            E_cold=cold.E, P_cold=collect(cold.P),
            streams=stream_list(seed, start_streams(CFG.start.start)))
    return RunState(seed, params, ps, cl, rngs, rng; opts,
                    rec=Recorder(ks; energies=NU.record_E, x0, L=params.L, tensor=NU.record_T),
                    prec=ParticleRecorder(ps, params; ks, cl),   # + pair observables
                    nsteps, dt, H0, V, w, T, Trel, start=merge(head, start),
                    recchan=NU.record_chan, vacf=NU.record_vacf, kick_modes=NU.kick_modes)
end

function one_realization(seed)
    base = joinpath(CFG.output.outdir, "equilibrium_$(A.tag)_r$(seed)")
    chk = base * ".chk"
    eos = run_fluid_settings().eos

    if isfile(chk)
        st = resume_run(chk)
        @printf("seed %d: resuming from %s at step %d of %d\n", seed, chk, st.n, st.nsteps)
    else
        st = new_run(seed, eos)
    end

    REP = max(1, st.nsteps ÷ 20)                     # a log line every 5% of the run
    wall0 = st.wall
    t0 = time()
    STOCH_WALL[] = 0.0          # the cost of the stochastic step of this run (since a resume)
    tchk = time()
    if st.n == 0
        # SR_KICK_MODES: the kick or the strain (none in the twin), then the first sample
        if st.kick !== nothing
            apply_kick!(st.ps, st.params, st.cl, eos, st.kick; eps=NU.kick, strain=NU.strain)
            kick_sample!(st.kick, st.ps, 0.0)
        end
        print_numbers(run_numbers(st.params, eos; srel0=P.srel0, Trel0=P.Trel0, v=P.boost,
                                  stochastic=!TESTS.novisc, dt=st.dt))
        runinfo(base, st, eos, 0, wall0, false)
    end

    # the checkpoints: every CFG.output.checkpoint_min minutes, never at the last step
    checkpoint_due(n) = n < st.nsteps && time() - tchk > 60 * CFG.output.checkpoint_min
    function records(n, wall)
        write_h5(base, st, eos, n, wall, false)
        runinfo(base, st, eos, n, wall, false)
    end
    function save(n)
        checkpoint!(chk, st, n, wall0 + time() - t0; records)
        tchk = time()
    end
    function after(st, n)
        if n % REP == 0 || n == st.nsteps
            report(st.mon, n * st.dt; label="seed $seed")
        end
        if checkpoint_due(n)
            save(n)
        end
        if n == TESTS.stop_after && n < st.nsteps   # a test: save, then stop
            save(n)
            @printf("seed %d: stopped after step %d (SR_STOP_AFTER)\n", seed, n)
            return :stop
        end
        return :go
    end

    record(st, n) = record_state!(st, n, eos; recn=A.rec_every,
                                  refresh=TESTS.novisc || TESTS.noham)
    r = strang_loop!(st, eos; visc=!TESTS.novisc, noham=TESTS.noham, recn=A.rec_every,
                     record, after,
                     failed=(err, n) -> leapfrog_failed(base, err, eos, st, n,
                                                        wall0 + time() - t0))
    r === :stopped && return

    wall = wall0 + time() - t0
    st.n = st.nsteps
    write_h5(base, st, eos, st.nsteps, wall, true)
    runinfo(base, st, eos, st.nsteps, wall, true)
    rm(chk; force=true)
    print_summary(st.mon; label="seed $seed")
    if SSCHEME && !isempty(sscheme_faillog())
        # the states without a Hamiltonian
        serialize(base * "_ssfail.jls", collect(sscheme_faillog()))
    end

    (; KE, Ht, acc) = st
    KE_late = KE[(end ÷ 2):end]
    @printf("seed %d: N=%d dt=%.2e steps=%d %.0f s  acc=(%.3f, %.3f)  KE/eq=%.3f  ΔH/H=%+.2e  guards=%s\n",
            seed, st.params.N, st.dt, st.nsteps, wall, acc[1], acc[2],
            sum(KE_late) / length(KE_late), Ht[end], guards())
    if st.opts.nresid != 1 || st.opts.reta != 1.0
        @printf("seed %d: %d residual sweeps per step, strength %g; stochastic step %.1f of %.0f s\n",
                seed, st.opts.nresid, st.opts.reta, stoch_wall(), wall)
    end
    if SSCHEME
        c = sscheme_counts()
        ss = minimum(q.s for q in st.ps)
        @printf("seed %d: S-scheme (form %s): %d solves from the label (%.2f Newton steps, %d fallbacks, %d without a state, %.2e with P_a < 0); %d states from the energy, %d refused at the wall (%.2e); smallest label now %.3f, smallest S_t now %.3f\n",
                seed, SS_FORM, c.solves, c.iters / max(1, c.solves), c.fallbacks,
                c.nostate, c.negP / max(1, c.solves), c.fromenergy, c.wall,
                c.wall / max(1, c.fromenergy), ss, minimum(q.St for q in st.ps))
    end
end

Threads.@threads for s in (CFG.output.seedoffset + CFG.output.seed0 * CFG.output.stride .+
                           (1:A.nreal))
    one_realization(s)
end
println("done")
