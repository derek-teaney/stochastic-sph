# rng.jl — the random numbers of a run: a registry of named streams (docs/module_plan.tex, "The random numbers").
#
# What it is for.  Every random number of a run comes from a named stream of the realization's seed.  No code makes a
# generator from a number of its own: it asks for a stream by name.
#
# How to ask.  rng_stream(seed, :name) gives one stream (kind :single); rng_streams(seed, :name, N) gives one per particle
# (kind :per_particle).  Use a per-particle family only where draws are made in parallel (the moves of the stochastic step):
# particle a always draws from its own stream, so the result does not depend on how the threads share the work.  Everything
# drawn in order (sweep orders, a start) uses a single stream.
#
# The seed of a stream is 1000 seed + offset; seed is the realization's (SR_SEEDOFFSET + SR_SEED0·SR_SEEDSTRIDE + i).
# An unknown name stops with the nearest registered name; asking with the wrong function (single or per particle) stops too.
#
# How to add a stream.  One line in RNG_STREAMS: a new offset (never used before, below 1000) and what the stream is for.
#
# The rules that keep runs reproducible.  Never change or reuse an offset: that changes every run that used it.  A retired
# stream keeps its line, commented, so that its offset is not taken again.  The offsets are below 1000, so the streams of
# different seeds never meet.
#
# Independence.  Julia hashes an integer seed (SHA-256) before seeding Xoshiro, so neighbouring seeds give unrelated streams.
# Within a per-particle family the seeds come from a master stream: Xoshiro(1000 seed + offset) gives N 64-bit numbers in
# turn, and number a seeds the Xoshiro of particle a.  Particle a's stream depends on (seed, a) only, not on N.
#
# State.  Streams advance as they are used.  Those of the run (:particles, :sweeps) live in RunState and are saved with the
# checkpoint, so a resumed run continues them; the streams of the start are used once and dropped.  Nothing in the step loop
# touches the registry: particle a draws from rngs[a].
#
# The streams (offsets 5 and ≥ 8 are free; 5 belonged to a removed start):
#! format: off
const RNG_STREAMS = Dict{Symbol,Tuple{Int,Symbol,String}}(
    # name => (offset, kind, what it is for)
    :particles => (1, :per_particle, "the moves of particle a in the stochastic step (its noise and its accept)"),
    :sweeps    => (2, :single, "the sweep orders and the shifts of the checkerboard grid"),
    :hot       => (3, :single, "the hot start's draw of (e_a, m_a)"),
    :lattice   => (4, :single, "the jitter of the lattice sites (tests; SimParams.seed)"),
    # 5: the Poisson positions of a removed start (tag pre-prune); not to be reused
    :hmc_draw  => (6, :single, "the hmc start's first draw of (e_a, m_a)"),
    :hmc_chain => (7, :single, "the hmc chain (heat bath, trajectory lengths, accept)"),
)
#! format: on
using Random

function rng_entry(name::Symbol, kind::Symbol)
    e = get(RNG_STREAMS, name, nothing)
    if e === nothing
        names = string.(keys(RNG_STREAMS))
        near = names[argmin([levenshtein(string(name), n) for n in names])]
        error("unknown random stream :$name (did you mean :$near?); the streams are in RNG_STREAMS (src/rng.jl)")
    end
    e[2] === kind || error("random stream :$name is $(e[2]): ask for it with " *
                           (e[2] === :single ? "rng_stream" : "rng_streams"))
    return e
end

# the seed of a stream (also SimParams.seed for :lattice)
stream_seed(seed::Integer, name::Symbol) = checked_seed(seed, rng_entry(name, :single)[1])

# 1000 seed + offset, stopping where it would overflow an Int rather than wrap
function checked_seed(seed::Integer, offset::Int)
    s, o1 = Base.mul_with_overflow(1000, Int(seed))
    t, o2 = Base.add_with_overflow(s, offset)
    if o1 || o2
        error("seed $seed is too large: 1000 seed + $offset overflows an Int")
    end
    return t
end

# one stream
rng_stream(seed::Integer, name::Symbol) = Xoshiro(stream_seed(seed, name))

# one stream per particle
rng_streams(seed::Integer, name::Symbol, N::Integer) = make_phys_rng(N,
                                                                     checked_seed(seed,
                                                                                  rng_entry(name,
                                                                                            :per_particle)[1]))

# "name seed, name seed, …": the seeds of the given streams (the run record)
stream_list(seed::Integer, names) = join(("$n $(checked_seed(seed, RNG_STREAMS[n][1]))"
                                          for n in names), ", ")

# N streams from the master Xoshiro(master_seed) (the per-particle family; tests call it with a seed of their own)
function make_phys_rng(N::Integer, master_seed::Integer)
    master = Xoshiro(master_seed)
    return Xoshiro[Xoshiro(rand(master, UInt64)) for _ in 1:N]
end
