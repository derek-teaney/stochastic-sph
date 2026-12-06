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

    # the dimensionless numbers of the run, physics / cutoff / noise (run_numbers)
    if numbers !== nothing
        rec["numbers"] = tomlval(numbers)
    end

    open(io -> TOML.print(io, rec; sorted=true), base * ".toml.tmp", "w")
    mv(base * ".toml.tmp", base * ".toml"; force=true)
    return base * ".toml"
end

# ── The dimensionless numbers of a run (docs/inputs_plan.tex, "The units", amendments) ──
# Three groups:
#   physics  what the fluid is, the same at every resolution: η/s, ζ/s, σ, g_eff,
#            η̂ = ℓ/ℓ_T = (η/s)/c_s, ζ̂, v, c_s², T_rel,0, s_rel,0; for a wave of wave number k
#            also kL, kℓ and kℓ_T = k/T_rel,0;
#   cutoff   the discretization: h/a, L/h, T_rel,0 h, ν₀/h, ℓ/h (ν₀ = (η/s)/T_rel,0,
#            ℓ = ν₀/c_s), and kh for a wave;
#   noise    the size of the fluctuations: the entropy per particle s_a, the noise ratio
#            ℓ/ℓ_Q = σ^(1/d) η̂ (ℓ_Q = s_rel,0^(−1/d)), the loop parameter of two dimensions,
#            shear part only, 1/(16π σ (η/s)²), and kℓ_Q for a wave.  They matter in
#            stochastic runs only (used = false otherwise).
# L: the box along the wave (or along x); gamma: the Lorentz factor of the flow.
function run_numbers(params, eos; srel0, Trel0, v=0.0, stochastic::Bool, k=nothing,
                     L=params.L[1])
    d = eos.d
    cs = sqrt(eos.cs2_val)
    γ = 1 / sqrt(1 - v^2)
    h = params.h
    ν0 = eta_by_s(eos) / Trel0
    ℓ = ν0 / cs
    ℓQ = srel0^(-1 / d)

    physics = (eta_by_s=eta_by_s(eos), zeta_by_s=zeta_by_s(eos), sigma=eos.σ, geff=g_eff(eos),
               etahat=eta_hat(eos), zetahat=zeta_hat(eos), v=v, cs2=eos.cs2_val,
               Trel0=Trel0, srel0=srel0)
    cutoff = (h_over_a=h / params.a, L_over_h=L / h, Trel0_h=Trel0 * h, nu0_over_h=ν0 / h,
              ell_over_h=ℓ / h)
    noise = (used=stochastic, s_a=γ * srel0 * params.vol, ell_over_ellQ=noise_ratio(eos),
             loop_shear=loop_shear(eos))
    if k !== nothing
        physics = merge(physics, (kL=k * L, kell=k * ℓ, kellT=k / Trel0))
        cutoff = merge(cutoff, (kh=k * h,))
        noise = merge(noise, (kellQ=k * ℓQ,))
    end
    return (physics=physics, cutoff=cutoff, noise=noise)
end

# The numbers at the start of a run, one line per group.
function print_numbers(io::IO, nb)
    show_group(name, g) = println(io, rpad(name, 9), join(("$k = $(round(v; sigdigits=4))"
                                                           for (k, v) in pairs(g)
                                                           if v isa Real && !(v isa Bool)), ", "))
    show_group("physics", nb.physics)
    show_group("cutoff", nb.cutoff)
    note = nb.noise.used ? "" : "  (not used: a deterministic run)"
    show_group("noise", nb.noise)
    isempty(note) || println(io, " "^9, strip(note))
    return nothing
end
print_numbers(nb) = print_numbers(stdout, nb)
