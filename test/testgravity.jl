# testgravity.jl — the ideal step in a static lapse (src/gravity.jl; docs/gravity.tex,
# stage A1), H = Σ_a N_a E_a with N = 1 + Φ0 cos(k·x):
#   1. flat space: a lapse of zero amplitude gives the force of NoGravity bit for bit;
#   2. the force −∂H/∂x_a against central differences of H, on a jittered lattice with a
#      wave in s and m;
#   3. the velocity ∂H/∂m_a = N_a v_a against central differences of H;
#   4. the ideal step conserves H and the labels; the error of H falls as Δt²;
#   5. the state of Tolman at rest is close to the force balance: the residual force falls
#      with h at fixed k.
#   6. a constant lapse N0 rescales time: H = N0 H_flat, so a step of Δt/N0 is the flat step
#      of Δt, to round-off.
# The viscous step (stage A2), with η/s = 0.1, ζ/s = 0.05:
#   7. K = Σ_a N_a K_a, with K_a each particle's term in flat space;
#   8. the viscous force −∂K/∂β against central differences of K;
#   9. a constant lapse with the viscosity: the full step of Δt/N0 is the flat step of Δt.
ENV["SPH_MODE"] = "deterministic"
using StaticArrays, LinearAlgebra, Printf
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"));
using .StochSPH
quiet(f) = redirect_stdout(f, devnull)
ok = true
function check(c, msg)
    println(c ? "  ✓ " : "  ✗ FAIL: ", msg)
    global ok &= c
end

eos = conformal_eos(2)
L = 0.5
kv = SVector(2π / L, 0.0)
Φ0 = 0.05

# A fluid on a jittered lattice with a wave in s and in m, in the background g.
function fluid(g; h=0.06, ha=2.0, jitter=0.3, eos=eos)
    S(x, y) = 1.0 + 0.1 * cos(2π * (x + 2y) / L)
    M(x, y) = SVector(0.05 * sin(2π * y / L), -0.03 * cos(2π * x / L))
    params, ps, cl, _ = quiet(() -> setup_ic(h, ha, eos, S, M; L, jitter, gravity=g))
    return params, ps, cl
end

# H = Σ_a N_a E_a of the present positions and momenta
function energy(ps, params, cl)
    rebuild_cell_list!(cl, ps)
    particle_volumes!(ps, params, cl)
    update_thermodynamics!(ps, eos)
    return total_energy(params.gravity, ps, 0.0)
end

println("1. flat space")
params0, ps0, cl0 = fluid(NoGravity())
paramsz, psz, clz = fluid(static_lapse(0.0, kv))
F0 = zeros(SVector{2,Float64}, params0.N)
Fz = similar(F0)
StochSPH.hamiltonian_force!(F0, ps0, params0, cl0, 0.0)
StochSPH.hamiltonian_force!(Fz, psz, paramsz, clz, 0.0)
check(F0 == Fz, "the force with Φ0 = 0 is the force of NoGravity, bit for bit")
check(total_energy(NoGravity(), ps0, 0.0) == sum(q.H for q in ps0),
      "flat space: total_energy is Σ_a E_a")

println("2. the force against differences of H")
g = static_lapse(Φ0, kv)
params, ps, cl = fluid(g)
N = params.N
F = zeros(SVector{2,Float64}, N)
energy(ps, params, cl)
StochSPH.hamiltonian_force!(F, ps, params, cl, 0.0)
δ = 1e-3 * params.a                  # smaller steps meet the round-off of H
errF = 0.0
scaleF = maximum(norm, F)
for a in 1:7:N, i in 1:2
    e = SVector(i == 1 ? δ : 0.0, i == 2 ? δ : 0.0)
    x = ps[a].x
    ps[a].x = x + e
    Hp = energy(ps, params, cl)
    ps[a].x = x - e
    Hm = energy(ps, params, cl)
    ps[a].x = x
    global errF = max(errF, abs(-(Hp - Hm) / 2δ - F[a][i]))
end
energy(ps, params, cl)
@printf("    N = %d, max |F| = %.3e, largest difference %.2e\n", N, scaleF, errF)
check(errF < 1e-5 * scaleF, "−∂H/∂x_a = the force, to 1e-5 of the largest force")

# the gravity term matters: without it the force is off by the size of E ∂N
Fg = [ps[a].H * norm(StochSPH.lapse_gradient(g, ps[a].x, 0.0)) for a in 1:N]
check(maximum(Fg) > 1e3 * errF,
      "the test resolves the term −E_a ∂N (largest $(maximum(Fg)))")

println("3. the velocity against differences of H")
v = zeros(SVector{2,Float64}, N)
StochSPH.hmc_velocity!(v, ps, params, cl, eos, 0.0)
δm = 1e-2 * maximum(norm(q.m) for q in ps)
errv = 0.0
for a in 1:7:N, i in 1:2
    e = SVector(i == 1 ? δm : 0.0, i == 2 ? δm : 0.0)
    m = ps[a].m
    ps[a].m = m + e
    Hp = energy(ps, params, cl)
    ps[a].m = m - e
    Hm = energy(ps, params, cl)
    ps[a].m = m
    global errv = max(errv, abs((Hp - Hm) / 2δm - v[a][i]))
end
energy(ps, params, cl)
vmax = maximum(norm, v)
@printf("    max |v| = %.3e, largest difference %.2e\n", vmax, errv)
check(errv < 1e-5 * vmax, "∂H/∂m_a = N_a v_a, to 1e-5 of the largest speed")
check(maximum(abs(lapse(g, q.x, 0.0) - 1) * norm(q.v) for q in ps) > 1e3 * errv,
      "the test resolves the lapse in the velocity")

println("4. conservation")
function run_ideal(dtfac, tend)
    params, ps, cl = fluid(g)
    s0 = [q.s for q in ps]
    H0 = total_energy(g, ps, 0.0)
    dt0 = dtfac * compute_dt(ps, params, eos; mode=:ideal)
    n = ceil(Int, tend / dt0)
    dt = tend / n
    dotm = zeros(SVector{2,Float64}, params.N)
    for i in 1:n
        leapfrog_step!(ps, params, cl, dt, (i - 1) * dt, eos, dotm)
    end
    H1 = total_energy(g, ps, 0.0)
    return (dH=abs(H1 - H0) / H0, ds=maximum(abs.([q.s for q in ps] .- s0)), n=n)
end
tend = 0.1
r1 = run_ideal(1.0, tend)
r2 = run_ideal(0.5, tend)
@printf("    ΔH/H = %.3e (%d steps), %.3e (%d steps): ratio %.2f\n", r1.dH, r1.n, r2.dH,
        r2.n, r1.dH / r2.dH)
check(r1.ds == 0 && r2.ds == 0, "the labels s_a are unchanged")
check(r1.dH < 1e-4, "H conserved to 1e-4 at the default Δt")
check(3.0 < r1.dH / r2.dH < 5.0, "the error of H falls as Δt² (ratio 3 to 5)")

println("5. the state of Tolman")
# The fluid at rest with T_rel = T0/N on the lattice: the residual force, relative to the
# force of the lapse on the energy alone, falls with h.
function tolman_residual(h)
    S = hydrostatic_entropy(g, eos, 1.0)
    M(x, y) = SVector(0.0, 0.0)
    params, ps, cl, _ = quiet(() -> setup_ic(h, 2.0, eos, S, M; L, gravity=g))
    F = zeros(SVector{2,Float64}, params.N)
    StochSPH.hamiltonian_force!(F, ps, params, cl, 0.0)
    Fgrav = maximum(q.H * norm(StochSPH.lapse_gradient(g, q.x, 0.0)) for q in ps)
    return maximum(norm, F) / Fgrav
end
ρ1 = tolman_residual(0.04)
ρ2 = tolman_residual(0.02)
@printf("    residual / gravity on the energy: %.3e (h = 0.04), %.3e (h = 0.02), ratio %.2f\n",
        ρ1, ρ2, ρ1 / ρ2)
check(ρ1 < 0.05, "the Tolman state balances the lapse to 5% at kh = 0.5")
check(ρ1 / ρ2 > 3.0, "the residual falls at least as h²")

println("6. a constant lapse")
N0 = 1.05
gc = NewtonianGravity(; phi=FieldMode(N0 - 1, SVector(0.0, 0.0)))
pf, psf, clf = fluid(NoGravity())
pc, psc, clc = fluid(gc)
dtc = compute_dt(psf, pf, eos; mode=:ideal)
dotm = zeros(SVector{2,Float64}, pf.N)
for i in 1:20
    leapfrog_step!(psf, pf, clf, dtc, (i - 1) * dtc, eos, dotm)
    leapfrog_step!(psc, pc, clc, dtc / N0, (i - 1) * dtc / N0, eos, dotm)
end
dx = maximum(norm(minimum_image(psf[a].x - psc[a].x, pf.L)) for a in 1:pf.N)
dm = maximum(norm(psf[a].m - psc[a].m) for a in 1:pf.N) / maximum(norm(q.m) for q in psf)
@printf("    after 20 steps: |Δx|/a = %.2e, |Δm|/max|m| = %.2e\n", dx / pf.a, dm)
check(dx < 1e-9 * pf.a && dm < 1e-9, "N0 = 1.05 with Δt/N0 is the flat run with Δt")

println("7. the dissipative function carries the lapse")
eosv = conformal_eos(2; η_by_s=0.1, ζ_by_s=0.05)
pf, psf, clf = fluid(NoGravity(); eos=eosv)
pg, psg, clg = fluid(g; eos=eosv)
Kf = zeros(pf.N)
Kg = zeros(pf.N)
βf = [q.v / q.T for q in psf]
StochSPH.bond_dissipation(psf, pf, clf, eosv, 0.0, βf; Kvec=Kf)
Ktot = StochSPH.bond_dissipation(psg, pg, clg, eosv, 0.0, βf; Kvec=Kg)
Nf = [lapse(g, q.x, 0.0) for q in psf]
errK = maximum(abs.(Kg .- Nf .* Kf)) / maximum(abs, Kf)
@printf("    K = %.4e, largest |K_a − N_a K_a,flat| / max K_a = %.1e\n", Ktot, errK)
check(errK < 1e-13, "each particle's term is N_a times its flat term")
check(abs(Ktot - sum(Kg)) < 1e-12 * abs(Ktot), "K is the sum of the terms")

println("8. the viscous force against differences of K")
Fv = zeros(SVector{2,Float64}, pg.N)
StochSPH.bond_dissipative_force!(Fv, psg, pg, clg, eosv, 0.0, βf)
δβ = 1e-4 * maximum(norm, βf)
errV = 0.0
for a in 1:7:pg.N, i in 1:2
    e = SVector(i == 1 ? δβ : 0.0, i == 2 ? δβ : 0.0)
    βp = copy(βf)
    βm = copy(βf)
    βp[a] += e
    βm[a] -= e
    Kp = StochSPH.bond_dissipation(psg, pg, clg, eosv, 0.0, βp)
    Km = StochSPH.bond_dissipation(psg, pg, clg, eosv, 0.0, βm)
    global errV = max(errV, abs(-(Kp - Km) / 2δβ - Fv[a][i]))
end
@printf("    max |F| = %.3e, largest difference %.2e\n", maximum(norm, Fv), errV)
check(errV < 1e-7 * maximum(norm, Fv), "F = −∂K/∂β_a with the lapse, to 1e-7")

println("9. a constant lapse with the viscosity")
pf, psf, clf = fluid(NoGravity(); eos=eosv)
pc, psc, clc = fluid(gc; eos=eosv)
dtv = compute_dt(psf, pf, eosv; mode=:viscous)
for i in 1:20
    generic_step!(psf, pf, clf, dtv, (i - 1) * dtv, eosv, dotm)
    generic_step!(psc, pc, clc, dtv / N0, (i - 1) * dtv / N0, eosv, dotm)
end
dx = maximum(norm(minimum_image(psf[a].x - psc[a].x, pf.L)) for a in 1:pf.N)
dm = maximum(norm(psf[a].m - psc[a].m) for a in 1:pf.N) / maximum(norm(q.m) for q in psf)
ds = maximum(abs(psf[a].s - psc[a].s) for a in 1:pf.N) / maximum(q.s for q in psf)
@printf("    after 20 steps: |Δx|/a = %.2e, |Δm|/max|m| = %.2e, |Δs|/max s = %.2e\n",
        dx / pf.a, dm, ds)
check(dx < 1e-9 * pf.a && dm < 1e-9 && ds < 1e-12,
      "N0 = 1.05 with Δt/N0 is the flat viscous run with Δt")
dtf = compute_dt(psf, pf, eosv; mode=:viscous)
dtc = compute_dt(psc, pc, eosv; mode=:viscous)
check(isapprox(dtc, dtf / N0; rtol=1e-12), "compute_dt divides the viscous step by N0")

println(ok ? "testgravity.jl: all passed" : "testgravity.jl: FAILED")
ok || exit(1)
