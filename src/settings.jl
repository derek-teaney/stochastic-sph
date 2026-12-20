# settings.jl — the inputs of a run: the table of every setting, and `setting`, through
# which every one is read.
#
#   setting(name)           the value of the environment variable `name`, parsed to the type
#                           of its default in the table
#   setting(name, default)  the same, for a setting whose default depends on the driver
#                           (varies in the table); for any other the default given must be
#                           the table's
#
# Strict (docs/focus_plan.tex, Q12): at load, any SR_* or SPH_* in the environment that is
# not in the table stops the run, with the nearest valid name; a retired name stops with its
# own message.
#
# A Bool must be 1/true/yes or 0/false/no (any case), a Symbol one of its allowed values, a
# number a number: anything else stops.
#
# Each call notes the name, the value used, the default and whether it was set.  The run
# record (runinfo.jl) writes them all, and [unused] lists the names set in the environment
# but never read (record only).
#
# `julia src/settings.jl --list` prints the table.
#
# Loaded first by load.jl.

const SETTINGS = Dict{String,NamedTuple{(:value, :default, :set),Tuple{Any,Any,Bool}}}()
const SETTING_ORDER = String[]

# The table.
#   type:     the Julia type the value is parsed to;
#   default:  the value when unset (nothing: it depends on the driver or on other settings,
#             said in `meaning`, and the call gives it);
#   allowed:  the values of a Symbol;
#   infra:    set by the batch scripts or the tests, read directly from ENV (never through
#             `setting`), not listed as unused.
spec(type, default, meaning; allowed=nothing, infra=false) = (; type, default, meaning,
                                                              allowed, infra)
#! format: off
const SETTING_SPECS = Dict{String,Any}(
    # the scheme (src/)
    "SPH_MODE"          => spec(Symbol, :stochastic, "stochastic (default) or deterministic: the tree-level Hamiltonian, no counterterms, no stochastic step; read by sph.jl"; allowed = (:stochastic, :deterministic)),
    "SPH_RENORM"        => spec(Symbol, nothing, "the renormalization: sscheme (default since 2026-12-07), split, or 0 (the tree level); read by sph.jl"),
    "SPH_SSCHEME_FORM"  => spec(Symbol, :measure, "the form of the S-scheme: measure (default) or exact"; allowed = (:measure, :exact)),
    "SPH_SSCHEME_BRHO"  => spec(Float64, nothing, "b_ρ, the exponent of the measure of the labels of the S-scheme (default D/2 + 1)"),
    "SPH_RENORM_VBAR"   => spec(Float64, 0.0, "V̄, the reference volume of split (0: the mean volume L²/N of the run)"),
    "SPH_POSITIONAL"    => spec(Int, 1, "the positional counterterm ω: 1 on (default; Wendland C2 and C4), 0 off"),
    "SPH_POSITIONAL_A2" => spec(Float64, 0.0, "the coefficient a_2 of the positional counterterm"),
    "SPH_KERNEL"        => spec(String, "wc4", "the kernel: wc4 (Wendland C4, default since 2026-12-07), wc2, wc6"; allowed = ("wc2", "wc4", "wc6")),
    "SR_RESID_ETA"      => spec(Float64, 1.0, "the strength of the residual sweep: its proposal variance (an effective viscosity) times this factor; the acceptance falls as it grows (stochastic.jl, stochastic_step!; docs/residual_plan.tex)"),
    "SR_RESID_SWEEPS"   => spec(Int, 1, "the number of residual sweeps per stochastic step, after (or before, with flip) the one stress sweep (stochastic.jl, stochastic_step!; docs/residual_plan.tex)"),
    "SPH_HASTINGS"      => spec(Bool, nothing, "the Hastings correction of the stochastic step (default on; off in hastings_baseline.jl)"),
    "SPH_GAMMA_MAX"     => spec(Float64, 100.0, "the largest Lorentz factor a particle may have"),
    "SPH_GLF_TOL"       => spec(Float64, 1e-10, "the tolerance of the implicit half steps of the generalized leapfrog"),
    "SPH_ZETA_FLOOR"    => spec(Float64, 0.01, "the floor of ζ_eff in units of η: ζ_eff = max(ζ + 2η(1/2 − 1/d), floor·η)"),
    # the run (examples/: equilibrium.jl and the other drivers)
    "SR_TRELH"          => spec(Float64, NaN, "T_rel,0 h, the rest-frame temperature of the run in units of 1/h (NaN: not set); exactly one of SR_TRELH, SR_SREL0HD (docs/inputs_plan.tex; run_fluid)"),
    "SR_SREL0HD"        => spec(Float64, NaN, "s_rel,0 h^d, the rest-frame entropy density of the run in units of h^-d (NaN: not set, then 2500: s_rel,0 = 10⁶ at h = 0.05); exactly one of SR_TRELH, SR_SREL0HD"),
    "SR_BOOST"          => spec(Float64, 0.0, "the speed v of the fluid along x"),
    "SR_ETABYS"         => spec(Float64, nothing, "η/s, the shear viscosity (equilibrium.jl, stability.jl: sqrt(0.5)·0.35 = 0.2475; sound.jl: 0.02; gaussian.jl: 0.002); η̂ = (η/s)/c_s = ℓ/ℓ_T is printed"),
    "SR_ZETABYS"        => spec(Float64, 0.0, "ζ/s, the bulk viscosity"),
    "SR_CS2"            => spec(Float64, nothing, "c_s² of the constant-c_s² EOS (equilibrium.jl: 0, the conformal fluid of d = 2; eos_measure.jl: 0.5)"),
    "SR_EOS_SIGMA"      => spec(Float64, 1.0, "σ, the entropy constant of the EOS: s = σ T^d (T/Λ)^x (docs/units_plan.tex)"),
    "SR_EOS_LAMBDAH"    => spec(Float64, NaN, "Λh, the scale of a non-conformal EOS in units of 1/h (NaN: not set, then: the run at its own scale, Λ = T_rel,0)"),
    "SR_H"              => spec(Float64, 0.05, "the kernel scale h"),
    "SR_PHYS_DIM"       => spec(Int, 2, "the physical dimension d of a deterministic run (sound.jl, gaussian.jl): 2, or 3 (a z-independent 3D fluid)"; allowed = (2, 3)),
    "SR_WAVE"           => spec(Symbol, :sound, "sound.jl: the plane wave, sound (default) or shear"; allowed = (:sound, :shear)),
    "SR_KH"             => spec(Float64, 0.0, "sound.jl: kh, so that h = kh/k (0, the default: h from SR_H)"),
    "SR_WAVE_AMP"       => spec(Float64, 1e-3, "sound.jl: the amplitude ε of the wave, δs/s (sound) or v (shear)"),
    "SR_PLOT"           => spec(Bool, true, "sound.jl, gaussian.jl: the figures (default on; needs PyPlot, the full project)"),
    "SR_START"          => spec(Symbol, nothing, "the start: cold, hot, hmc, or file: a saved state of the same fluid (SR_START_DIR) (equilibrium.jl: default hmc; stability.jl: hot)"; allowed = (:cold, :hot, :hmc, :file)),
    "SR_START_DIR"      => spec(String, nothing, "with SR_START=file: the directory of saved states; the run of seed n starts from its one file *_r<n>_start.h5 (start.jl, file_start!)"),
    "SR_START_SAVE"     => spec(Bool, true, "save the state after the start as <base>_start.h5 (start.jl, save_start_state), for SR_START=file"),
    "SR_HMC_N"          => spec(Int, 200, "the number of hybrid Monte Carlo updates of the hmc start"),
    "SR_HMC_TAU"        => spec(Float64, 0.0, "the length of an HMC trajectory (0: L/c_s)"),
    "SR_HMC_DTFAC"      => spec(Float64, nothing, "the HMC step / the acoustic step (0.35; hmc_positions.jl 0.5)"),
    "SR_HMC_TAUJIT"     => spec(Float64, nothing, "the random fraction of an HMC trajectory length (0.5; hmc_positions.jl 0)"),
    "SR_DTFAC"          => spec(Float64, 1.0, "Δt / the default time step"),
    "SR_KHMAX"          => spec(Float64, nothing, "the largest kh recorded (equilibrium.jl, hmc_positions.jl 1.5; eos_measure.jl, volume_fluctuations.jl 3)"),
    "SR_RECORD_E"       => spec(Bool, true, "record the energy modes E_k (always in motion)"),
    "SR_RECORD_CHAN"    => spec(Bool, true, "with SPH_HASTINGS: record the channel counters of the stochastic step, proposed and accepted noise per stress channel and residual direction (stochastic.jl, color_sweep_hastings!; .h5 hast_chan, 16 × records)"),
    "SR_KICK_MODES"     => spec(String, "", "the shear modes n along y (\"1,2,3\"; q_n = 2πn/L_y) sampled every step, Σ m_x sin and cos (kick.jl; .h5 kick_*); empty: off"),
    "SR_KICK"           => spec(Float64, 0.0, "with SR_KICK_MODES: the kick, m_a += ε w_aV_a sin(q_n y_a) x̂ at the start of a new run (kick.jl); 0 is the twin"),
    "SR_STRAIN"         => spec(Float64, 0.0, "with SR_KICK_MODES: the step strain, x_a += (γ/q_n) sin(q_n y_a) x̂ at the start of a new run (kick.jl)"),
    "SR_ERES_GAMMA"     => spec(Float64, 0.0, "the rate γ_E of the energy residual: the deterministic step in generic_step! (0 is off), and the stochastic sweeps with SR_ERES_SWEEPS (energy_residual.jl, stochastic.jl; docs/residual_moves.tex sec:energy, sec:edet)"),
    "SR_ERES_KAPPA"     => spec(String, "star", "where C T² of the energy residual's κ is taken: star (default: the mean state of the star, unchanged by its move; no Hastings factor) or state (the centre's own state, with the Hastings factor) (stochastic.jl, eres_move!)"; allowed = ("state", "star")),
    "SR_ERES_SWEEPS"    => spec(Int, 0, "the number of energy residual sweeps per stochastic step, after the residual sweeps (before them with flip); 0 is off (stochastic.jl, eres_sweep!; docs/residual_moves.tex sec:energy)"),
    "SR_DISSIPATION"    => spec(Symbol, :stars, "the stochastic and deterministic viscous steps: stars (default: the stress and residual sweeps, the bond dissipation) or quads (the viscous move and the heat bath on sets of four, quads.jl; docs/four_particle.tex) or sstar (the short star: a stress move and a redraw on the star of each anchor within R_s, sstar.jl; docs/short_star.tex)"; allowed = (:stars, :quads, :sstar)),
    "SR_SSTAR_R"        => spec(Float64, 2.0, "with SR_DISSIPATION=sstar, the support R_s of the short star in units of the spacing a (R_s < 2h)"),
    "SR_SSTAR_WEIGHT"   => spec(Symbol, :kernel, "with SR_DISSIPATION=sstar, the weight of a bond: kernel (default: the bond weight −W′(r)/r of the kernel with support R_s) or flat ((1 − r²/R_s²)²); both times V_b, normalized to tr 𝓜_a = 2"; allowed = (:kernel, :flat)),
    "SR_SSTAR_MOVES"    => spec(Symbol, :both, "with SR_DISSIPATION=sstar, the moves of the stochastic step: both (default: the stress move, then the redraw), stress or redraw"; allowed = (:both, :stress, :redraw)),
    "SR_SSTAR_REDRAW"   => spec(Symbol, :full, "with SR_DISSIPATION=sstar, the redraw: full (default: the residual of the whole star, 3n − 9 numbers) or quads (four members of the star drawn at random, their residual about their own linear fit redrawn: 3 numbers, χ of the star)"; allowed = (:full, :quads)),
    "SR_SSTAR_NRD"      => spec(Int, 1, "with SR_DISSIPATION=sstar, the redraws per anchor and turn (default 1); each is an exact move with its own vote, so any number keeps the equilibrium; fixed for the run"),
    "SR_SSTAR_TAUB"     => spec(Float64, 0.0, "with SR_DISSIPATION=sstar, τ_b/Δt of the deterministic filter (the mean of the redraw, u_c → its linear fit on each star) in generic_step!; 0 is off"),
    "SR_QUAD_MOVES"     => spec(Symbol, :both, "with SR_DISSIPATION=quads, the moves of the stochastic step: both (default), visc (the viscous move alone), bath (the heat bath alone) or tri (the viscous move on the triangles of the partners, the anchor dropped; also the deterministic step)"; allowed = (:both, :visc, :bath, :tri)),
    "SR_QUAD_BATH_P"    => spec(Float64, 1.0, "with SR_DISSIPATION=quads and the heat bath on: the probability of the heat-bath sweep in a step, drawn per step (default 1: every step)"),
    "SR_QUAD_BATH_N"    => spec(Int, 1, "with SR_DISSIPATION=quads and the heat bath on: the heat-bath sweep only every n-th step (default 1); with SR_DTFAC = 1/n it keeps the rate of the bath per unit time"),
    "SR_QUAD_ORIENT"    => spec(Symbol, :random, "with SR_DISSIPATION=quads, the orientation of the sectors in the stochastic step: random (default: an angle for each anchor at each step, from its stream) or fixed (SR_QUAD_ANGLE0, as the deterministic step)"; allowed = (:random, :fixed)),
    "SR_QUAD_FRAME"     => spec(Symbol, :lab, "with SR_DISSIPATION=quads, the frame in which the partners of an anchor are chosen: lab (default: the distances and angles in the lab), fluid (those of the frame of the anchor's fluid, the separation along its velocity stretched by γ) or cell (the frame of the plain totals of the cell within SR_QUAD_CELL_R of the anchor, and the partners inside the cell; docs/cell_frame.tex)"; allowed = (:lab, :fluid, :cell)),
    "SR_QUAD_RULE"      => spec(Symbol, :nearest6, "with SR_DISSIPATION=quads, the rule for the partners: nearest6 (default: of the six nearest, the triangle closest to the sector centres) or sectors (the nearest in each of three sectors, docs/cell_frame.tex)"; allowed = (:nearest6, :sectors)),
    "SR_QUAD_CELL_R"    => spec(Float64, 1.0, "with SR_QUAD_FRAME=cell, the radius of the cell around the anchor in units of h (docs/cell_frame.tex)"),
    "SR_QUAD_WHEN"      => spec(Symbol, :step, "with SR_DISSIPATION=quads, when the sets are chosen: step (default: all at the start of the step, V_eff from the counts) or turn (each at the turn of its anchor in the sweep, from the present state, V_eff = V_q/K; docs/cell_frame.tex)"; allowed = (:step, :turn)),
    "SR_QUAD_ANGLE0"    => spec(Float64, 10.0, "with SR_DISSIPATION=quads, the direction (degrees) from which the three sectors are measured, in the deterministic step and with SR_QUAD_ORIENT=fixed"),
    "SR_QUAD_TAUB"      => spec(Float64, 0.0, "with SR_DISSIPATION=quads, τ_b/Δt of the deterministic filter δy_c = −(Δt/τ_b) a_c u in generic_step! (in units of the step Δt: 1 is the mean of one heat-bath draw per set and step; 0 is off)"),
    "SR_ERES_HE"        => spec(Float64, 1.0, "h_e/h, the length of the kernel of the energy residual (≤ 1)"),
    "SR_RECORD_VIR"     => spec(Bool, true, "with SR_RECORD_T: record the xy pair virial and its split into the neighbour arrangement at the mean pressure and the pressure fluctuations (hmc.jl, virial_split; .h5 T0 rows 4:7)"),
    "SR_RECORD_PARTS"   => spec(Bool, true, "with SR_RECORD_T: accumulate the parts of the Helfand moment in the ideal step (kinetic, arrangement, pressure fluctuations, other, the moves, Σ P_a V_a, the energy moment; hmc.jl, HP_ROWS; docs/helfand_moments.tex, sec:parts); .h5 HG rows 21:45"),
    "SR_RECORD_VACF"    => spec(Bool, false, "record the velocity autocorrelation of the particles, with its split into the kernel average and the rest (vacf.jl; docs/vacf_plan.tex; .h5 vacf_*)"),
    "SR_RECORD_T"       => spec(Bool, true, "record the stress T^ij_k, T^ij at k = 0 and the Helfand moments G^ij = Σ x^i m^j (measure.jl, record_tensor!; docs/kernel_dynamics.tex sec:aniso)"),
    "SR_NOVISC"         => spec(Bool, false, "test: no stochastic step (ideal SPH only)"),
    "SR_NOHAM"          => spec(Bool, false, "test: no ideal step (positions frozen)"),
    "SR_HFIX"           => spec(Bool, false, "stability.jl: rescale the s_a after each stochastic step to restore H"),
    "SR_SEED0"          => spec(Int, nothing, "the seed offset of the realizations (equilibrium.jl, stability.jl 0; the HMC drivers 1); set by nersc/array.sh"),
    "SR_SEEDSTRIDE"     => spec(Int, 1, "seeds SEED0·STRIDE + 1 …: NREAL when an array task runs NREAL seeds"),
    "SR_SEEDOFFSET"     => spec(Int, 0, "added to every seed (new realizations of a set)"),
    "SR_V"              => spec(Float64, 0.0, "eos_measure.jl: the speed of the bath"),
    "SR_BURN"           => spec(Float64, 1 / 3, "eos_measure.jl: the fraction of the updates discarded"),
    "SR_OUTDIR"         => spec(String, nothing, "the output directory (the drivers: the current directory; other scripts: their own default)"),
    "SR_CHECKPOINT_MIN" => spec(Float64, 20.0, "minutes of wall time between checkpoints"),
    "SR_STOP_AFTER"     => spec(Int, 0, "test: stop after this step, after a checkpoint"),
    "SR_SMOKE"          => spec(Bool, false, "a few short cases (moment_det.jl)"),
    # infrastructure: the batch scripts and the tests (read from ENV directly)
    "SR_REPO"           => spec(String, nothing, "nersc/: the checkout a campaign runs"; infra = true),
    "SR_THREADS"        => spec(String, nothing, "nersc/node.sh: Julia threads per task"; infra = true),
    "SR_OUTROOT"        => spec(String, nothing, "nersc/node.sh: the output root"; infra = true),
    "SR_JULIA_MODULE"   => spec(String, nothing, "nersc/: the Julia module"; infra = true),
    "SR_PLOTPROJECT"    => spec(String, nothing, "nersc/: the Julia project of the plots"; infra = true),
    "SR_TESTPROJECT"    => spec(String, nothing, "test/run.sh: the Julia project of the tests"; infra = true),
    "SR_TESTOUT"        => spec(String, nothing, "test/physics: the output directory"; infra = true),
    "SR_TEST_QUICK"     => spec(String, nothing, "tests: shorter runs"; infra = true),
    "SR_TMP"            => spec(String, nothing, "tests: the temporary directory"; infra = true),
    "SR_NOCACHE"        => spec(String, nothing, "test/regress/step.jl: no StochCache"; infra = true),
    "SR_DATADIR"        => spec(String, nothing, "analysis scripts: the data directory"; infra = true),
    "SR_FIGDIR"         => spec(String, nothing, "analysis scripts: the figure directory"; infra = true),
)
#! format: on

function parse_bool(name, s)
    t = lowercase(strip(s))
    return t in ("1", "true", "yes") ? true :
           t in ("0", "false", "no") ? false :
           error("setting $name=$s: a Bool must be 1, true, yes or 0, false, no")
end
parse_setting(::Type{Float64}, s) = parse(Float64, s)
parse_setting(::Type{Int}, s) = parse(Int, s)
parse_setting(::Type{Symbol}, s) = Symbol(s)
parse_setting(::Type{<:AbstractString}, s) = String(s)

# setting may be called from threads (SimParams in a run)
const SETTINGS_LOCK = ReentrantLock()

function setting(name::AbstractString, default)
    sp = get(SETTING_SPECS, name, nothing)
    sp === nothing &&
        error("setting $name is not in the table SETTING_SPECS (src/settings.jl)")
    sp.default === nothing || isequal(sp.default, default) ||
        error("setting $name: the default $default given differs from the table's $(sp.default) (src/settings.jl)")

    set = haskey(ENV, name)
    if !set
        value = default
    elseif default isa Bool
        value = parse_bool(name, ENV[name])
    else
        value = try
            parse_setting(typeof(default), ENV[name])
        catch err
            if err isa ArgumentError
                error("setting $name=$(ENV[name]): not a $(typeof(default))")
            else
                rethrow()
            end
        end
    end
    sp.allowed === nothing || value in sp.allowed ||
        error("setting $name=$value: the values are $(join(sp.allowed, ", "))")

    lock(SETTINGS_LOCK) do
        haskey(SETTINGS, name) || push!(SETTING_ORDER, name)
        SETTINGS[name] = (value=value, default=default, set=set)
    end
    return value
end
function setting(name::AbstractString)
    sp = get(SETTING_SPECS, name, nothing)
    sp === nothing &&
        error("setting $name is not in the table SETTING_SPECS (src/settings.jl)")
    sp.default === nothing &&
        error("setting $name: its default depends on the driver; give it, setting(name, default)")
    return setting(name, sp.default)
end

# Retired settings: a hard stop at load time, so that a script or campaign file that still
# sets one fails at once instead of being silently ignored.
#
# The campaign files that used them are kept as the record of what was run
# (nersc/README.md, "Retired settings").
#! format: off
const RETIRED_SETTINGS = Dict(
    "SR_KERNEL_METRIC" => "removed on 2026-12-04 (docs/kernel_dynamics.tex, sec:aniso): the kernel round in the lab with the noise stays the best; the metric kernel is in the tag kernel-metric",
    "SR_ETAS" => "replaced on 2026-11-28; since 2026-12-06 SR_ETABYS (docs/inputs_plan.tex): a run from before 2026-11-28 is SR_ETABYS = SR_ETAS with SR_EOS_SIGMA = 1 + c_s² (3/2 at d = 2, 4/3 at d = 3; nersc/convert_campaign.py)",
    "SR_ZETAS" => "replaced on 2026-11-28; since 2026-12-06 SR_ZETABYS = SR_ZETAS, with SR_EOS_SIGMA = 1 + c_s² for a run from before 2026-11-28 (nersc/convert_campaign.py)",
    "SR_JITTER" => "removed on 2026-11-28 (docs/module_plan.tex, The jitter): a production run starts on the lattice (cold, hot) or from hybrid Monte Carlo (SR_START=hmc), which samples the positions; the jitter of the sites stays for tests (setup_ic)",
    "SR_S0" => "renamed SR_SREL0 on 2026-11-23, replaced by SR_SREL0HD on 2026-12-06: SR_SREL0HD = SR_S0 × h^d, h the run's SR_H (docs/inputs_plan.tex; nersc/convert_campaign.py)",
    "SR_SREL0" => "replaced by SR_SREL0HD on 2026-12-06 (docs/inputs_plan.tex): SR_SREL0HD = SR_SREL0 × h^d, h the run's SR_H (0.0025 at h = 0.05; a line that sets SR_H needs its own factor); or SR_TRELH = T_rel,0 h",
    "SR_ETAHAT" => "replaced by SR_ETABYS on 2026-12-06 (docs/inputs_plan.tex): SR_ETABYS = c_s × SR_ETAHAT, exactly what the code computed (c_s = 1/√2 for the conformal fluid of d = 2)",
    "SR_ZETAHAT" => "replaced by SR_ZETABYS on 2026-12-06 (docs/inputs_plan.tex): SR_ZETABYS = c_s × SR_ZETAHAT",
    "SR_EOS_SLAMBDA" => "replaced by SR_EOS_LAMBDAH on 2026-12-06 (docs/inputs_plan.tex): SR_EOS_LAMBDAH = h (SR_EOS_SLAMBDA/σ)^(1/d), h the run's SR_H",
    "SPH_SSCHEME_BETA" => "renamed SPH_SSCHEME_BRHO on 2026-11-26: b_ρ, the exponent of the measure of the labels (β is u^μ/T in the notes; docs/sscheme_plan.tex, P4b)",
    "SPH_MEASURE" => "removed on 2026-11-27 (docs/focus_plan.tex, Q2): the Liouville measure is the only one; SPH_MEASURE=einstein is in the tag pre-prune",
    "SPH_DISSIPATION" => "removed on 2026-11-27 (docs/focus_plan.tex, Q5): the inverse-moment step (moment) is the only viscous step; the others are in the tag pre-prune",
    "SPH_IDEAL" => "removed on 2026-11-27 (docs/focus_plan.tex, Q6): the generalized leapfrog is the only ideal step; SPH_IDEAL=particle and grid are in the tag pre-prune",
    "SR_GRID" => "the grid step was removed on 2026-11-27 (docs/focus_plan.tex, Q6; tag pre-prune)",
    "SPH_HAMILTONIAN" => "removed on 2026-11-27 (docs/focus_plan.tex, Q7): the n-scheme (energy Hamiltonian, number volume) is the only one; SPH_HAMILTONIAN=smoothed is in the tag pre-prune",
    "SPH_VOLUME" => "removed on 2026-11-27 (docs/focus_plan.tex, Q7): the number volume V_a = 1/n_a is the only one; SPH_VOLUME=entropy is in the tag pre-prune",
    "SR_POSITIONS" => "removed on 2026-11-27 (docs/focus_plan.tex, Q9): SR_START = cold | hot | hmc says where and how a run starts (lattice = cold or hot); poisson is in the tag pre-prune",
    "SR_HMC_SHIFT_TOTALS" => "removed on 2026-11-27: the lattice totals are not those of the target state (they lack the energy of the fluctuations), so the shift moved the start off the requested β^μ; the hmc start keeps the totals of its sample",
    "SR_BATH" => "removed on 2026-11-27 (docs/focus_plan.tex, Q9): the start is always at the requested state (the former nominal); totals is in the tag pre-prune",
    "SR_LAMBDA" => "removed on 2026-11-27 (docs/focus_plan.tex, Q1): the residual move always has λ = 1; λ ≠ 1 is in the tag pre-prune",
)
#! format: on
for (name, why) in RETIRED_SETTINGS
    haskey(ENV, name) &&
        error("setting $name is retired: $why.  Unset it (to rerun an old campaign line, replace $name= by the new name).")
end

# Unknown names stop (the nearest valid name in the message): a misspelled setting must not
# be silently ignored.
function levenshtein(a::AbstractString, b::AbstractString)
    a, b = collect(a), collect(b)
    d = collect(0:length(b))
    for i in 1:length(a)
        prev = d[1]
        d[1] = i
        for j in 1:length(b)
            cur = d[j + 1]
            d[j + 1] = min(d[j + 1] + 1, d[j] + 1, prev + (a[i] == b[j] ? 0 : 1))
            prev = cur
        end
    end
    return d[end]
end
nearest_setting(name) = argmin(n -> levenshtein(name, n), collect(keys(SETTING_SPECS)))
for name in sort(collect(keys(ENV)))
    (startswith(name, "SR_") || startswith(name, "SPH_")) || continue
    haskey(SETTING_SPECS, name) ||
        error("setting $name is not a setting of this code (src/settings.jl, SETTING_SPECS): did you mean " *
              "$(nearest_setting(name))?  `julia src/settings.jl --list` lists them.")
end

# The raw string of a setting, or nothing, not recorded: only to choose how a setting is
# then read with `setting` (sph.jl: SPH_RENORM=split or sscheme is read as a Symbol, 0 as a
# Bool).
setting_peek(name::AbstractString) = get(ENV, name, nothing)

# every setting read so far, in the order first read: name => (value, default, set)
settings_read() = lock(() -> [n => SETTINGS[n] for n in SETTING_ORDER], SETTINGS_LOCK)

# the settings set in the environment but never read (not the infrastructure): name => value.
# The run record's [unused].
unused_settings() = lock(SETTINGS_LOCK) do
    Dict{String,String}(n => ENV[n]
                        for n in keys(ENV)
                        if haskey(SETTING_SPECS, n) && !SETTING_SPECS[n].infra &&
                               !haskey(SETTINGS, n))
end

# julia src/settings.jl --list: the table
if abspath(PROGRAM_FILE) == (@__FILE__) && "--list" in ARGS
    for n in sort(collect(keys(SETTING_SPECS)))
        sp = SETTING_SPECS[n]
        d = sp.default === nothing ? "(see meaning)" : repr(sp.default)
        allowed = sp.allowed === nothing ? "" : "  [$(join(sp.allowed, " | "))]"
        println(rpad(n, 21), rpad(string(sp.type), 8), rpad(d, 16), sp.meaning, allowed)
    end
end
