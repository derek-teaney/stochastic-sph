# runinfo.jl — the run record: what a run ran and how it went, <base>.toml next to its data
# (docs/codeplan.tex, "The run record").
#
# Generated from the values the code used, never typed in:
#
#   [run]         driver, tag, seed, command-line arguments
#   [config]      the inputs of the driver, grouped (equilibrium.jl, RunConfig; optional)
#   [sim]         every field of SimParams
#   [eos]         every field of the equation of state
#   [stochastic]  every field of StochOptions (absent if the run has no stochastic step)
#   [settings]    every setting read through `setting` (settings.jl): value, default, set
#   [unused]      the settings set in the environment but never read so far, with their
#                 values (settings.jl, unused_settings)
#   [driver]      quantities the driver derives (time step, steps, entropy per particle, ...)
#   [start]       how the initial state was made
#   [provenance]  commit (+dirty and a hash of the diff), Julia, threads, host, Slurm, date
#   [outcome]     progress and results; rewritten at each checkpoint and at the end
#
# write_record(base; run, params, eos, opts, driver, start, outcome) writes it (atomically:
# <base>.toml.tmp, then renamed) and returns the path.
#
# Python reads it with tomllib; nersc/collect_runs.jl gathers the records of a campaign into
# one table.

using TOML

# a value TOML can hold: numbers, strings, booleans, arrays and tables
tomlval(v::Union{Bool,Integer,AbstractString}) = v
tomlval(v::AbstractFloat) = Float64(v)
tomlval(v::Symbol) = string(v)
tomlval(v::Nothing) = "none"
tomlval(v::Union{AbstractVector,Tuple}) = [tomlval(x) for x in v]
tomlval(v::NamedTuple) = Dict{String,Any}(string(k) => tomlval(x) for (k, x) in pairs(v))
tomlval(v::AbstractDict) = Dict{String,Any}(string(k) => tomlval(x) for (k, x) in v)
function tomlval(v)
    if isstructtype(typeof(v)) && fieldcount(typeof(v)) > 0
        return fields_table(v)
    else
        return string(nameof(typeof(v)))
    end
end

# every field of a struct, by name
fields_table(x) =
    Dict{String,Any}(string(k) => tomlval(getfield(x, k)) for k in fieldnames(typeof(x)))
fields_table(::Nothing) = Dict{String,Any}()

settings_table() =
    Dict{String,Any}(n => Dict{String,Any}("value" => tomlval(s.value),
                                           "default" => tomlval(s.default),
                                           "set" => s.set)
                     for (n, s) in settings_read())

# The settings of a resumed run (resume_run, run.jl): a resumed run restores its RunState
# but reads every setting again from the environment of the new job, the renormalization
# included.
#
# Each setting read both by the run (the [settings] of its record) and now must have the
# same value; the place of the output and when to checkpoint or stop may differ.
#
# No record: nothing to compare.
const RESUME_MAY_DIFFER = ("SR_OUTDIR", "SR_CHECKPOINT_MIN", "SR_STOP_AFTER")
function check_resume_settings(record::AbstractString)
    isfile(record) || return nothing
    old = get(TOML.parsefile(record), "settings", Dict{String,Any}())

    diff = String[]
    for (n, s) in settings_read()
        (n in RESUME_MAY_DIFFER || !haskey(old, n)) && continue
        v = tomlval(s.value)
        v0 = old[n]["value"]
        isequal(v, v0) || push!(diff, "$n = $(repr(v)) (the run had $(repr(v0)))")
    end

    isempty(diff) ||
        error("resuming $record with different settings: " * join(diff, "; ") *
              ".  Resume with the settings of the run (or start a new run).")
    return nothing
end

function provenance()
    dir = @__DIR__
    commit, dirty, diffhash = "unknown", false, ""
    try
        commit = readchomp(`git -C $dir rev-parse --short HEAD`)
        dirty = !success(`git -C $dir diff --quiet HEAD`)
        if dirty
            diffhash = string(hash(read(`git -C $dir diff HEAD`)); base=16)
        end
    catch
    end

    slurm_job = get(ENV, "SLURM_ARRAY_JOB_ID", get(ENV, "SLURM_JOB_ID", ""))
    Dict{String,Any}("commit" => commit * (dirty ? "+dirty" : ""), "diff_hash" => diffhash,
                     "julia" => string(VERSION), "threads" => Threads.nthreads(),
                     "host" => gethostname(), "slurm_job" => slurm_job,
                     "slurm_task" => get(ENV, "SLURM_ARRAY_TASK_ID", ""),
                     "date" => Libc.strftime("%Y-%m-%dT%H:%M:%S", time()))
end

function write_record(base::AbstractString; run=NamedTuple(), params=nothing, eos=nothing,
                      opts=nothing, driver=NamedTuple(), start=NamedTuple(),
                      outcome=NamedTuple(), config=nothing, numbers=nothing)
    rec = Dict{String,Any}("run" => tomlval(run),
                           "sim" => fields_table(params),
                           "eos" => fields_table(eos),
                           "settings" => settings_table(),
                           "unused" => unused_settings(),
                           "driver" => tomlval(driver),
                           "start" => tomlval(start),
                           "provenance" => provenance(),
                           "outcome" => tomlval(outcome))
    if opts !== nothing
        rec["stochastic"] = fields_table(opts)
    end
    # the driver's inputs, grouped (equilibrium.jl RunConfig)
    if config !== nothing
        rec["config"] = tomlval(config)
    end

    # the dimensionless numbers of the run, fluid / cutoff / derived (run_numbers)
    if numbers !== nothing
        rec["numbers"] = tomlval(numbers)
    end

    open(io -> TOML.print(io, rec; sorted=true), base * ".toml.tmp", "w")
    mv(base * ".toml.tmp", base * ".toml"; force=true)
    return base * ".toml"
end

# ── The numbers of a run (docs/defaults_plan.tex, stage 0) ───────────────────────
# The lengths: ℓ_T = 1/T_rel, ℓ_S = s_rel^(−1/d), ℓ = ν = (η/s)/T_rel (without 1/c_s since
# 2026-12-07); λ = (ℓ_S/ℓ)^d = 1/(σ (η/s)^d).  Three groups:
#   fluid    ℓ, λ, c_s², ζ/η, v (and whether the noise is used: a deterministic run has
#            no λ);
#   cutoff   the labels ℓ/h, h/a, L/h, the kernel, Δt; and kh, kℓ for a wave of wave number k;
#   derived  s_a, T_rel,0 h, η/s, σ, g_eff, the loop parameter of two dimensions (shear part
#            only, 1/(16π σ (η/s)²) = λ/16π at d = 2), ℓ/ℓ_S = λ^(−1/d), T_rel,0, s_rel,0; and
#            kL, kℓ_S for a wave.  λ, s_a and the loop matter in stochastic runs only.
# L: the box along the wave (or along x); dt: the time step, when known.
function run_numbers(params, eos; srel0, Trel0, v=0.0, stochastic::Bool, k=nothing,
                     L=params.L[1], dt=nothing)
    d = eos.d
    γ = 1 / sqrt(1 - v^2)
    h = params.h
    ℓ = eta_by_s(eos) / Trel0
    ℓS = srel0^(-1 / d)
    ζη = eta_by_s(eos) == 0 ? NaN : zeta_by_s(eos) / eta_by_s(eos)

    fluid = (ell=ℓ, lambda=noise_lambda(eos), cs2=eos.cs2_val, zeta_over_eta=ζη, v=v,
             noise_used=stochastic)
    cutoff = (ell_over_h=ℓ / h, h_over_a=h / params.a, L_over_h=L / h,
              kernel=string(nameof(typeof(params.kernel))))
    dt === nothing || (cutoff = merge(cutoff, (dt=dt,)))
    derived = (s_a=γ * srel0 * params.vol, Trel0_h=Trel0 * h, eta_by_s=eta_by_s(eos),
               zeta_by_s=zeta_by_s(eos), sigma=eos.σ, geff=g_eff(eos),
               loop_shear=loop_shear(eos), ell_over_ellS=noise_ratio(eos), Trel0=Trel0,
               srel0=srel0)
    if k !== nothing
        cutoff = merge(cutoff, (kh=k * h, kell=k * ℓ))
        derived = merge(derived, (kL=k * L, kellS=k * ℓS))
    end
    return (fluid=fluid, cutoff=cutoff, derived=derived)
end

# The numbers at the start of a run, one line per group.
function print_numbers(io::IO, nb)
    fmt(v::Real) = string(round(v; sigdigits=4))
    fmt(v) = string(v)
    show_group(name, g) = println(io, rpad(name, 9),
                                  join(("$k = $(fmt(v))" for (k, v) in pairs(g)
                                        if !(v isa Bool)), ", "))
    show_group("fluid", nb.fluid)
    nb.fluid.noise_used || println(io, " "^9, "(λ, s_a and the loop not used: a deterministic run)")
    show_group("cutoff", nb.cutoff)
    show_group("derived", nb.derived)
    return nothing
end
print_numbers(nb) = print_numbers(stdout, nb)

# The inputs from the labels (docs/defaults_plan.tex, eq. inputs): ℓ/h, λ and σ give
#   η/s = (σλ)^(−1/d),  T_rel,0 h = (η/s)/(ℓ/h),  s_rel,0 h^d = σ (T_rel,0 h)^d
# (the conformal fluid), and with h/a the entropy per particle at rest on the hexagonal
# lattice of two dimensions, s_a = s_rel,0 h²/(n h²), n h² = (2/√3)(h/a)² (the snapped box
# changes it slightly).  The settings are SR_ETABYS, SR_EOS_SIGMA and SR_TRELH.
function labels_to_inputs(; ell_h, lambda, h_a=nothing, sigma=9.0, d=2)
    etabys = (sigma * lambda)^(-1 / d)
    trelh = etabys / ell_h
    srel0hd = sigma * trelh^d
    s_a = (h_a === nothing || d != 2) ? NaN : srel0hd / (2 / sqrt(3) * h_a^2)
    settings = "SR_ETABYS=$(etabys) SR_EOS_SIGMA=$(sigma) SR_TRELH=$(trelh)"
    return (; eta_by_s=etabys, sigma, Trel0_h=trelh, srel0_hd=srel0hd, s_a, settings)
end
