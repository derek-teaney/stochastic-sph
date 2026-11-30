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
# A static shift with the lapse (stage B), χ = χ0 cos(k·x):
#  10. the force and the velocity N_a v_a − N^i_a of the ideal step against differences of
#      H = Σ_a (N_a E_a − N^i_a m_a,i);
#  11. the viscous step: ∂K/∂β⃗ and ∂K/∂β^τ against differences of K (the covariant bond
#      difference), and Σ_a (β^τ_a ∂K/∂β^τ_a + β⃗_a·∂K/∂β⃗_a) = 2K;
#  12. the viscous step: ΣΔs = 2KΔt; the Killing energy H is kept up to the curvature of
#      the fields across a bond, a rate below 5e-3 of 2K (the discrete K r: 2e-3 at kh = 1,
#      falling as (kh)²; the star centre gives 7e-2, gravity.tex, Stages B and C);
#  13. the equilibrium at coordinate rest, β^μ = (∂_t)^μ/T0 (β^τ = N/T0, β⃗ = N^i/T0): with
#      the discrete K r (the default) K = 0; with K at the midpoint its K, over that of the
#      same flow in flat space, falls as (kh)².
# A lapse and a shift that oscillate (stage C):
#  14. the generalized leapfrog is symmetric: the step of −Δt from t + Δt undoes the step of
#      Δt from t;
#  15. energy_rate, ∂H/∂t at a fixed state, against central differences of H in t;
#  16. the energy balance of the ideal step, H(T) − H(0) = ∫ ∂H/∂t dt (the trapezoid rule
#      on the states of the steps), to O(Δt²).
# The volume factor Ψ (stage D1, the ideal step):
#  17. with a static Ψ, the lapse and the shift: the force and the velocity against
#      differences of H (the proper lengths in the volumes, |p| with g^ij, the kinetic term);
#  18. a uniform Ψ0 is a flat run in the box scaled by s = √(1 + 2Ψ0): positions s x,
#      momenta m/s, the same labels, to round-off after 20 steps.
# A Ψ that oscillates, with the lapse and the shift (stage D2):
#  19. the energy balance of the ideal step, H(T) − H(0) = ∫ ∂H/∂t dt, to O(Δt²);
#  20. the viscous step: ∂K/∂β⃗ and ∂K/∂β^τ against differences of K (the extrinsic
#      curvature −∂_tΨ δ_ij), Σ_a (β^τ ∂K/∂β^τ + β⃗·∂K/∂β⃗) = 2K, and ΣΔs = 2KΔt.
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
# The box after the lattice snaps it: the fields take their wave vectors from it, so that
# they are periodic on the box of the run.
snapped(h, ha) = quiet(() -> SimParams(L, L, h, ha)).L
Lb = snapped(0.06, 2.0)                    # the box of fluid() at its defaults
kv = SVector(2π / Lb[1], 0.0)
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
    g = static_lapse(Φ0, SVector(2π / snapped(h, 2.0)[1], 0.0))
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

println("10. the ideal step with a shift")
# a lapse along x and a shift along the diagonal, |N^i| ≤ 0.05
function lapse_and_shift(Lbox)
    kφ = SVector(2π / Lbox[1], 0.0)
    kχ = SVector(2π / Lbox[1], 2π / Lbox[2])
    χ0 = 0.05 / norm(kχ)
    return NewtonianGravity(; phi=FieldMode(Φ0, kφ), chi=FieldMode(χ0, kχ; phase=0.3))
end
gs = lapse_and_shift(Lb)
ps_, pss, cls = fluid(gs)
Fs = zeros(SVector{2,Float64}, ps_.N)
vs = similar(Fs)
energy(pss, ps_, cls)
StochSPH.hamiltonian_force!(Fs, pss, ps_, cls, 0.0)
StochSPH.hmc_velocity!(vs, pss, ps_, cls, eos, 0.0)
δx = 1e-3 * ps_.a
δp = 1e-2 * maximum(norm(q.m) for q in pss)
errFs = 0.0
errvs = 0.0
for a in 1:7:ps_.N, i in 1:2
    e = SVector(i == 1 ? 1.0 : 0.0, i == 2 ? 1.0 : 0.0)
    x = pss[a].x
    pss[a].x = x + δx * e
    Hp = energy(pss, ps_, cls)
    pss[a].x = x - δx * e
    Hm = energy(pss, ps_, cls)
    pss[a].x = x
    global errFs = max(errFs, abs(-(Hp - Hm) / 2δx - Fs[a][i]))
    m = pss[a].m
    pss[a].m = m + δp * e
    Hp = energy(pss, ps_, cls)
    pss[a].m = m - δp * e
    Hm = energy(pss, ps_, cls)
    pss[a].m = m
    global errvs = max(errvs, abs((Hp - Hm) / 2δp - vs[a][i]))
end
energy(pss, ps_, cls)
shift_force = maximum(norm(StochSPH.shift_gradient(gs, q.x, 0.0) * q.m) for q in pss)
@printf("    force: largest difference %.2e (max |F| %.2e, shift term %.2e)\n", errFs,
        maximum(norm, Fs), shift_force)
@printf("    velocity: largest difference %.2e (max |v| %.2e, shift 0.05)\n", errvs,
        maximum(norm, vs))
check(errFs < 1e-5 * maximum(norm, Fs) && shift_force > 1e3 * errFs,
      "the force −∂H/∂x_a with the shift term m_j ∂N^j, resolved")
check(errvs < 1e-5 * maximum(norm, vs), "the velocity ∂H/∂m_a = N_a v_a − N^i_a")

println("11. the viscous step with a shift: derivatives of K")
pv, psv, clv = fluid(gs; eos=eosv)
βv = [q.v / q.T for q in psv]
τv = [1 / q.T for q in psv]
Fk = zeros(SVector{2,Float64}, pv.N)
dKdτ = zeros(pv.N)
K0 = StochSPH.bond_dissipation(psv, pv, clv, eosv, 0.0, βv, τv)
StochSPH.bond_dissipative_force!(Fk, psv, pv, clv, eosv, 0.0, βv, τv; dKdτ)
δβ = 1e-4 * maximum(norm, βv)
δτ = 1e-4 * maximum(τv)
errβ = 0.0
errτ = 0.0
for a in 1:7:pv.N
    for i in 1:2
        e = SVector(i == 1 ? δβ : 0.0, i == 2 ? δβ : 0.0)
        βp = copy(βv)
        βm = copy(βv)
        βp[a] += e
        βm[a] -= e
        Kp = StochSPH.bond_dissipation(psv, pv, clv, eosv, 0.0, βp, τv)
        Km = StochSPH.bond_dissipation(psv, pv, clv, eosv, 0.0, βm, τv)
        global errβ = max(errβ, abs(-(Kp - Km) / 2δβ - Fk[a][i]))
    end
    τp = copy(τv)
    τm = copy(τv)
    τp[a] += δτ
    τm[a] -= δτ
    Kp = StochSPH.bond_dissipation(psv, pv, clv, eosv, 0.0, βv, τp)
    Km = StochSPH.bond_dissipation(psv, pv, clv, eosv, 0.0, βv, τm)
    global errτ = max(errτ, abs((Kp - Km) / 2δτ - dKdτ[a]))
end
euler = sum(τv .* dKdτ) - sum(dot(βv[a], Fk[a]) for a in 1:pv.N)
@printf("    ∂K/∂β⃗: largest difference %.2e (max %.2e); ∂K/∂β^τ: %.2e (max %.2e)\n",
        errβ, maximum(norm, Fk), errτ, maximum(abs, dKdτ))
@printf("    Σ (β^τ ∂K/∂β^τ + β⃗·∂K/∂β⃗) / 2K = %.15f\n", euler / (2K0))
check(errβ < 1e-7 * maximum(norm, Fk), "∂K/∂β⃗ = −F with the covariant difference")
check(errτ < 1e-7 * maximum(abs, dKdτ) && maximum(abs, dKdτ) > 0,
      "∂K/∂β^τ = the energies delivered by the tractions")
check(abs(euler / (2K0) - 1) < 1e-12, "Euler: Σ (β^τ ∂K/∂β^τ + β⃗·∂K/∂β⃗) = 2K")

println("12. the viscous step and the Killing energy")
# the change of H in one step of Δt/16 (the error of O(Δt²) removed), over 2KΔt
function killing_rate(h)
    gk = lapse_and_shift(snapped(h, 2.0))
    pv, psv, clv = fluid(gk; eos=eosv, h)
    dt = compute_dt(psv, pv, eosv; mode=:viscous) / 16
    H0 = total_energy(gk, psv, 0.0)
    K, ΣΔs = StochSPH.viscous_step_energy!(psv, pv, clv, dt, 0.0, eosv)
    StochSPH.update_state!(psv, pv, clv, eosv)
    H1 = total_energy(gk, psv, 0.0)
    return (rel=(H1 - H0) / (2K * dt), entropy=ΣΔs / (2K * dt))
end
k1 = killing_rate(0.06)
k2 = killing_rate(0.03)
@printf("    ΔH/(2KΔt) = %.3e (h = 0.06), %.3e (h = 0.03): ratio %.2f; ΣΔs/(2KΔt) = %.12f\n",
        k1.rel, k2.rel, k1.rel / k2.rel, k1.entropy)
check(abs(k1.entropy - 1) < 1e-12, "the entropy produced is 2KΔt")
check(abs(k1.rel) < 5e-3 && abs(k2.rel) < 5e-3,
      "the Killing energy is kept, to 5e-3 of 2K per unit time")

println("13. the equilibrium at coordinate rest")
# the Killing vector at T0 = 1, β^τ = N, β⃗ = N^i, against the same flow in flat space
function equilibrium_ratio(h)
    gs = lapse_and_shift(snapped(h, 2.0))
    pf, psf, clf = fluid(NoGravity(); eos=eosv, h, jitter=0.0)
    pg, psg, clg = fluid(gs; eos=eosv, h, jitter=0.0)
    flow = [StochSPH.shift(gs, q.x, 0.0) for q in psg]
    τN = [lapse(gs, q.x, 0.0) for q in psg]
    Kg = StochSPH.bond_dissipation(psg, pg, clg, eosv, 0.0, flow, τN)
    Kf = StochSPH.bond_dissipation(psf, pf, clf, eosv, 0.0, flow, ones(pf.N))
    return Kg / Kf
end
qd = equilibrium_ratio(0.03)               # kh = 0.53, the discrete K r (the default)
StochSPH.DISCRETE_SHIFT_KR[] = false       # K at the midpoint
q1 = equilibrium_ratio(0.03)
q2 = equilibrium_ratio(0.015)              # kh = 0.27
StochSPH.DISCRETE_SHIFT_KR[] = true
@printf("    K(equilibrium)/K(flat flow): discrete %.1e; midpoint %.3e (h = 0.03), %.3e (h = 0.015), ratio %.2f\n",
        qd, q1, q2, q1 / q2)
check(qd < 1e-20, "with the discrete K r the equilibrium does not dissipate")
check(q1 < 0.1, "with K at the midpoint it dissipates much less than the flow in flat space")
check(q1 / q2 > 3, "and its dissipation falls as (kh)²")

println("14. the leapfrog with fields that depend on time is symmetric")
function oscillating(Lbox)
    kφ = SVector(2π / Lbox[1], 0.0)
    kχ = SVector(2π / Lbox[1], 2π / Lbox[2])
    χ0 = 0.05 / norm(kχ)
    phi = FieldMode(Φ0, kφ; omega=8.0)
    chi = FieldMode(χ0, kχ; phase=0.3, omega=11.0)
    return NewtonianGravity(; phi, chi)
end
go = oscillating(Lb)
po, pso, clo = fluid(go)
x0 = [q.x for q in pso]
m0 = [q.m for q in pso]
dto = compute_dt(pso, po, eos; mode=:ideal)
t0 = 0.3
Fo = zeros(SVector{2,Float64}, po.N)
v0o = similar(Fo)
v1o = similar(Fo)
StochSPH.generalized_leapfrog!(pso, po, clo, eos, dto, t0, Fo, v0o, v1o; tol=1e-14)
moved = maximum(norm(minimum_image(pso[a].x - x0[a], po.L)) for a in 1:po.N)
StochSPH.generalized_leapfrog!(pso, po, clo, eos, -dto, t0 + dto, Fo, v0o, v1o; tol=1e-14)
backx = maximum(norm(minimum_image(pso[a].x - x0[a], po.L)) for a in 1:po.N)
backm = maximum(norm(pso[a].m - m0[a]) for a in 1:po.N) / maximum(norm, m0)
@printf("    moved %.2e a; back to %.1e a in x, %.1e in m\n", moved / po.a, backx / po.a,
        backm)
check(backx < 1e-11 * po.a && backm < 1e-11, "the step of −Δt undoes the step of Δt")

println("15. ∂H/∂t at a fixed state")
po, pso, clo = fluid(go)
energy(pso, po, clo)
rate = energy_rate(go, pso, t0)
δt = 1e-4                    # round-off ~ 2e-7, truncation (ωδt)²/6 ~ 2e-7
fd = (total_energy(go, pso, t0 + δt) - total_energy(go, pso, t0 - δt)) / 2δt
@printf("    ∂H/∂t = %.6e, difference of H %.6e\n", rate, fd)
check(abs(rate - fd) < 1e-6 * abs(rate), "energy_rate is ∂H/∂t, to 1e-6")

println("16. the energy balance of the ideal step")
function balance(dtfac, tend)
    po, pso, clo = fluid(go)
    dt0 = dtfac * compute_dt(pso, po, eos; mode=:ideal)
    n = ceil(Int, tend / dt0)
    dt = tend / n
    H0 = total_energy(go, pso, 0.0)
    work = 0.0
    rate0 = energy_rate(go, pso, 0.0)
    dotm = zeros(SVector{2,Float64}, po.N)
    for i in 1:n
        leapfrog_step!(pso, po, clo, dt, (i - 1) * dt, eos, dotm)
        rate1 = energy_rate(go, pso, i * dt)
        work += dt * (rate0 + rate1) / 2
        rate0 = rate1
    end
    H1 = total_energy(go, pso, tend)
    return (ΔH=H1 - H0, work=work, miss=(H1 - H0 - work) / abs(work))
end
b1 = balance(1.0, 0.2)
b2 = balance(0.5, 0.2)
@printf("    ΔH/H0 = %.3e; (ΔH − ∫∂H/∂t)/∫∂H/∂t = %.3e (Δt), %.3e (Δt/2): ratio %.2f\n",
        b1.ΔH / total_energy(go, fluid(go)[2], 0.0), b1.miss, b2.miss, b1.miss / b2.miss)
check(abs(b1.miss) < 1e-2, "H(T) − H(0) = ∫ ∂H/∂t dt to 1% of the work at the default Δt")
check(3 < b1.miss / b2.miss < 5, "the error of the balance falls as Δt²")

println("17. the ideal step with a static Ψ")
function with_psi(Lbox)
    kφ = SVector(2π / Lbox[1], 0.0)
    kχ = SVector(2π / Lbox[1], 2π / Lbox[2])
    kψ = SVector(0.0, 2π / Lbox[2])
    phi = FieldMode(Φ0, kφ)
    chi = FieldMode(0.05 / norm(kχ), kχ; phase=0.3)
    psi = FieldMode(0.05, kψ; phase=0.7)
    return NewtonianGravity(; phi, chi, psi)
end
gp = with_psi(Lb)
pp, psp, clp = fluid(gp)
Fp = zeros(SVector{2,Float64}, pp.N)
vp = similar(Fp)
energy(psp, pp, clp)
StochSPH.hamiltonian_force!(Fp, psp, pp, clp, 0.0)
StochSPH.hmc_velocity!(vp, psp, pp, clp, eos, 0.0)
δx = 1e-3 * pp.a
δp = 1e-2 * maximum(norm(q.m) for q in psp)
errFp = 0.0
errvp = 0.0
for a in 1:7:pp.N, i in 1:2
    e = SVector(i == 1 ? 1.0 : 0.0, i == 2 ? 1.0 : 0.0)
    x = psp[a].x
    psp[a].x = x + δx * e
    Hp = energy(psp, pp, clp)
    psp[a].x = x - δx * e
    Hm = energy(psp, pp, clp)
    psp[a].x = x
    global errFp = max(errFp, abs(-(Hp - Hm) / 2δx - Fp[a][i]))
    m = psp[a].m
    psp[a].m = m + δp * e
    Hp = energy(psp, pp, clp)
    psp[a].m = m - δp * e
    Hm = energy(psp, pp, clp)
    psp[a].m = m
    global errvp = max(errvp, abs((Hp - Hm) / 2δp - vp[a][i]))
end
energy(psp, pp, clp)
# the size of the terms of Ψ: the force without Ψ, and the velocity without the scale
gnp = NewtonianGravity(; phi=gp.phi, chi=gp.chi)
pq, psq, clq = fluid(gnp)
Fq = zeros(SVector{2,Float64}, pq.N)
StochSPH.hamiltonian_force!(Fq, psq, pq, clq, 0.0)
dF = maximum(norm(Fp[a] - Fq[a]) for a in 1:pp.N)
@printf("    force: largest difference %.2e (max |F| %.2e; Ψ changes F by %.2e)\n", errFp,
        maximum(norm, Fp), dF)
@printf("    velocity: largest difference %.2e (max |v| %.2e)\n", errvp, maximum(norm, vp))
check(errFp < 1e-5 * maximum(norm, Fp) && dF > 1e3 * errFp,
      "the force −∂H/∂x_a with Ψ, the terms of Ψ resolved")
check(errvp < 1e-5 * maximum(norm, vp), "the velocity ∂H/∂m_a with Ψ")

println("18. a uniform Ψ0 is a rescaled box")
Ψ0 = 0.04
s0 = sqrt(1 + 2Ψ0)
gu = NewtonianGravity(; psi=FieldMode(Ψ0, SVector(0.0, 0.0)))
pu, psu, clu = fluid(gu; jitter=0.3)
# the flat box s0 L with the lattice spacing s0 a (h/a scaled by 1/s0): the same lattice
pf, psf, clf, _ = quiet(() -> setup_ic(0.06, 2.0 / s0, eos, (x, y) -> 1.0,
                                       (x, y) -> SVector(0.0, 0.0); L=s0 * L))
check(pf.N == pu.N && isapprox(pf.L, s0 * pu.L; rtol=1e-14), "the two lattices match")
for a in 1:pu.N
    psf[a].x = s0 * psu[a].x
    psf[a].m = psu[a].m / s0
    psf[a].s = psu[a].s
end
rebuild_cell_list!(clf, psf)
StochSPH.update_state!(psf, pf, clf, eos)
StochSPH.update_state!(psu, pu, clu, eos)
dtu = compute_dt(psu, pu, eos; mode=:ideal)
for i in 1:20
    leapfrog_step!(psu, pu, clu, dtu, (i - 1) * dtu, eos, dotm)
    leapfrog_step!(psf, pf, clf, dtu, (i - 1) * dtu, eos, dotm)
end
dxu = maximum(norm(minimum_image(psf[a].x - s0 * psu[a].x, pf.L)) for a in 1:pu.N)
dmu = maximum(norm(psf[a].m - psu[a].m / s0) for a in 1:pu.N) /
      maximum(norm(q.m) for q in psf)
@printf("    after 20 steps: |Δx|/a = %.2e, |Δm|/max|m| = %.2e\n", dxu / pf.a, dmu)
check(dxu < 1e-9 * pf.a && dmu < 1e-9, "the run in Ψ0 is the flat run in the box s0 L")

println("19. the energy balance with Ψ(t)")
function with_psi_t(Lbox)
    kφ = SVector(2π / Lbox[1], 0.0)
    kχ = SVector(2π / Lbox[1], 2π / Lbox[2])
    kψ = SVector(2π / Lbox[1], 2π / Lbox[2])
    phi = FieldMode(Φ0, kφ; omega=8.0)
    chi = FieldMode(0.05 / norm(kχ), kχ; phase=0.3, omega=11.0)
    psi = FieldMode(0.05, kψ; phase=0.7, omega=9.0)
    return NewtonianGravity(; phi, chi, psi)
end
gt = with_psi_t(Lb)
function balance_psi(dtfac, tend)
    pt, pst, clt = fluid(gt)
    dt0 = dtfac * compute_dt(pst, pt, eos; mode=:ideal)
    n = ceil(Int, tend / dt0)
    dt = tend / n
    H0 = total_energy(gt, pst, 0.0)
    work = 0.0
    rate0 = energy_rate(pst, pt, clt, eos, 0.0)
    dotm = zeros(SVector{2,Float64}, pt.N)
    for i in 1:n
        leapfrog_step!(pst, pt, clt, dt, (i - 1) * dt, eos, dotm)
        rate1 = energy_rate(pst, pt, clt, eos, i * dt)
        work += dt * (rate0 + rate1) / 2
        rate0 = rate1
    end
    H1 = total_energy(gt, pst, tend)
    return (H1 - H0 - work) / abs(work)
end
m1 = balance_psi(1.0, 0.2)
m2 = balance_psi(0.5, 0.2)
@printf("    (ΔH − ∫∂H/∂t)/∫∂H/∂t = %.3e (Δt), %.3e (Δt/2): ratio %.2f\n", m1, m2, m1 / m2)
check(abs(m1) < 1e-2 && 3 < m1 / m2 < 5, "H(T) − H(0) = ∫ ∂H/∂t dt to O(Δt²) with Ψ(t)")

println("20. the viscous step with Ψ(t)")
pw, psw, clw = fluid(gt; eos=eosv)
βw = [q.v / q.T for q in psw]
τw = [1 / q.T for q in psw]
Fw = zeros(SVector{2,Float64}, pw.N)
dKdτw = zeros(pw.N)
tw = 0.11                                   # ∂_tΨ ≠ 0 here
Kw0 = StochSPH.bond_dissipation(psw, pw, clw, eosv, tw, βw, τw)
StochSPH.bond_dissipative_force!(Fw, psw, pw, clw, eosv, tw, βw, τw; dKdτ=dKdτw)
δβ = 1e-4 * maximum(norm, βw)
δτ = 1e-4 * maximum(τw)
errβw = 0.0
errτw = 0.0
for a in 1:7:pw.N
    for i in 1:2
        e = SVector(i == 1 ? δβ : 0.0, i == 2 ? δβ : 0.0)
        βp = copy(βw)
        βm = copy(βw)
        βp[a] += e
        βm[a] -= e
        Kp = StochSPH.bond_dissipation(psw, pw, clw, eosv, tw, βp, τw)
        Km = StochSPH.bond_dissipation(psw, pw, clw, eosv, tw, βm, τw)
        global errβw = max(errβw, abs(-(Kp - Km) / 2δβ - Fw[a][i]))
    end
    τp = copy(τw)
    τm = copy(τw)
    τp[a] += δτ
    τm[a] -= δτ
    Kp = StochSPH.bond_dissipation(psw, pw, clw, eosv, tw, βw, τp)
    Km = StochSPH.bond_dissipation(psw, pw, clw, eosv, tw, βw, τm)
    global errτw = max(errτw, abs((Kp - Km) / 2δτ - dKdτw[a]))
end
eulerw = (sum(τw .* dKdτw) - sum(dot(βw[a], Fw[a]) for a in 1:pw.N)) / (2Kw0)
# the step recomputes the volumes at its time tw, so its K is its own
Kstep, ΣΔsw = StochSPH.viscous_step_energy!(psw, pw, clw, 1e-4, tw, eosv)
@printf("    ∂K/∂β⃗: %.2e (max %.2e); ∂K/∂β^τ: %.2e (max %.2e); Euler %.15f\n", errβw,
        maximum(norm, Fw), errτw, maximum(abs, dKdτw), eulerw)
check(errβw < 1e-7 * maximum(norm, Fw) && errτw < 1e-7 * maximum(abs, dKdτw),
      "∂K/∂β⃗ and ∂K/∂β^τ with the curvature of Ψ(t)")
check(abs(eulerw - 1) < 1e-12, "Euler: the entropy produced is 2K")
check(abs(ΣΔsw / (2 * Kstep * 1e-4) - 1) < 1e-12, "ΣΔs = 2KΔt in the step")

println(ok ? "testgravity.jl: all passed" : "testgravity.jl: FAILED")
ok || exit(1)
