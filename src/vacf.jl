# SR_RECORD_VACF: the velocity autocorrelation of the particles (docs/vacf_plan.tex,
# sec:code).
#
# Sampled once per step after the ideal step (its last refresh leaves v_a up to date), with
# the mean velocity of the box removed.  Each sample keeps v_a and the kernel average
#     v̄_a = Σ_b W_ab V_b v_b / Σ_b W_ab V_b      (b = a included),
# and δv_a = v_a − v̄_a.  For every lag the sums over particles and origins of
#     v·v, v̄·v̄, δv·δv, v̄(t)·δv(0),
# each as xx and yy, are accumulated with the number of origins: the run's sums can be added
# over runs, and they survive a checkpoint (the recorder is part of RunState).
#
# Two grids of lags: every step to FINE_NLAG steps, every COARSE_EVERY steps to
# COARSE_NLAG samples (the tail).

const VACF_FINE_NLAG = 256
const VACF_COARSE_EVERY = 16
const VACF_COARSE_NLAG = 256

# one grid of lags: a ring of the last nlag + 1 samples and the sums
mutable struct VacfGrid
    every :: Int                  # steps between samples
    nlag  :: Int                  # the lags 0:nlag, in samples
    ring  :: Array{Float64,3}     # (vx, vy, v̄x, v̄y) × N × (nlag + 1)
    sums  :: Matrix{Float64}      # 8 × (nlag + 1): vv, v̄v̄, δvδv, v̄δv, each xx then yy
    count :: Vector{Int}          # the origins summed at each lag
    nsamp :: Int                  # the samples taken
end

function VacfGrid(every, nlag, N)
    ring = zeros(4, N, nlag + 1)
    return VacfGrid(every, nlag, ring, zeros(8, nlag + 1), zeros(Int, nlag + 1), 0)
end

mutable struct VacfRecorder
    fine   :: VacfGrid
    coarse :: VacfGrid
    dt     :: Float64             # the time step (the lag unit of the fine grid)
    cur    :: Matrix{Float64}     # the present sample, 4 × N
    wall   :: Float64             # the wall time spent here (s)
end

function VacfRecorder(N, dt)
    fine = VacfGrid(1, VACF_FINE_NLAG, N)
    coarse = VacfGrid(VACF_COARSE_EVERY, VACF_COARSE_NLAG, N)
    return VacfRecorder(fine, coarse, dt, zeros(4, N), 0.0)
end

# v_a and v̄_a of the present state, the mean velocity of the box removed, into vr.cur
function vacf_sample!(vr::VacfRecorder, ps, params, cl)
    nl = neighbor_list!(cl, ps, params.h)
    N = length(ps)
    vmean = sum(q.v for q in ps) / N

    Threads.@threads for a in 1:N
        num = zero(SVector{2,Float64})
        den = 0.0
        for b in neighbors(nl, a)
            r = minimum_image(ps[a].x - ps[b].x, params.L)
            wV = kernel_W(norm(r), params.h, params.kernel) * ps[b].V
            num += wV * ps[b].v
            den += wV
        end
        vbar = num / den - vmean
        v = ps[a].v - vmean
        vr.cur[1, a] = v[1]
        vr.cur[2, a] = v[2]
        vr.cur[3, a] = vbar[1]
        vr.cur[4, a] = vbar[2]
    end
    return vr
end

# put the present sample into the ring of g and add its products with every stored origin
function vacf_accumulate!(g::VacfGrid, cur)
    nr = g.nlag + 1
    slot = g.nsamp % nr + 1
    g.ring[:, :, slot] .= cur
    nmax = min(g.nsamp, g.nlag)
    N = size(cur, 2)

    # one lag per task: each writes only its own column of the sums
    Threads.@threads for l in 0:nmax
        o = (g.nsamp - l) % nr + 1
        s = zeros(8)
        @inbounds for a in 1:N
            vx, vy, bx, by = cur[1, a], cur[2, a], cur[3, a], cur[4, a]
            vx0, vy0 = g.ring[1, a, o], g.ring[2, a, o]
            bx0, by0 = g.ring[3, a, o], g.ring[4, a, o]
            dx, dy = vx - bx, vy - by
            dx0, dy0 = vx0 - bx0, vy0 - by0
            s[1] += vx * vx0
            s[2] += vy * vy0
            s[3] += bx * bx0
            s[4] += by * by0
            s[5] += dx * dx0
            s[6] += dy * dy0
            s[7] += bx * dx0
            s[8] += by * dy0
        end
        g.sums[:, l+1] .+= s
        g.count[l+1] += 1
    end

    g.nsamp += 1
    return g
end

# after the ideal step of step n
function vacf_step!(vr::VacfRecorder, ps, params, cl, n)
    t0 = time_ns()
    vacf_sample!(vr, ps, params, cl)
    vacf_accumulate!(vr.fine, vr.cur)
    n % vr.coarse.every == 0 && vacf_accumulate!(vr.coarse, vr.cur)
    vr.wall += (time_ns() - t0) / 1e9
    return vr
end

# the datasets of the .h5: the sums (8 × lags), the counts, the lag times, the wall time
function vacf_series(vr::VacfRecorder)
    lag(g) = collect(0:g.nlag) .* (g.every * vr.dt)
    return (vacf_fine_sums=vr.fine.sums, vacf_fine_count=vr.fine.count,
            vacf_fine_t=lag(vr.fine), vacf_coarse_sums=vr.coarse.sums,
            vacf_coarse_count=vr.coarse.count, vacf_coarse_t=lag(vr.coarse),
            vacf_N=[size(vr.cur, 2)], vacf_wall=[vr.wall])
end
