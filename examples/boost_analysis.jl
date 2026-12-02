# boost_analysis.jl — campaign `boost` (docs/boost.tex): a fluid moving with v along x.
#
# Direction-resolved complex correlators of U = (E, M_x, M_y) for k along the flow (k = k x̂)
# and across it (k = k ŷ), against
#   equal time: the susceptibilities χ_ij = ∂⟨U_i⟩/∂θ_j, θ = (−β⁰, β^x, β^y)
#               (boost.tex, eq. chi)
#   dynamics:   C(k,τ) = Σ_n P_n χ e^{−iω_n τ}, with the linearized modes of the density frame
#               (src/linear_modes.jl) at the order of BOOST_PREDICT (minimal, first,
#               exact: the default, both).
#
# Figures docs/figs/boost_*.png:
#   boost_static.png   C_AA(k,0)/χ_AA against kh, A = E, M_x, M_y, both directions, each v
#   boost_shear.png    k ∥ v: Re and Im of C_yy(k,τ)/C_yy(k,0) (advected shear) with the
#                      prediction
#   boost_par.png      k ∥ v: Re C_xx and Re C_EE normalized (Doppler-shifted sound)
#   boost_perp.png     k ⊥ v: Re C_yy (sound across the flow) and Re C_xx (shear + sound)
#   boost_fit.png      fitted advection speed Ω/k and damping Γ of the shear modes against v
#   boost_gamma.png    the fitted Γ of the shear mode and the hydrodynamic Γ, not as a ratio
#
# Run (login node):  julia --project examples/boost_analysis.jl [dir]
using PyPlot, StaticArrays, LinearAlgebra, Printf, Random, HDF5, Serialization, TOML
isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
using .StochSPH: read_equilibrium, srel0_of, linear_modes, mode_index
const DIR = length(ARGS) > 0 ? ARGS[1] : joinpath(ENV["SCRATCH"], "sph", "boost")
const FIGD = get(ENV, "SR_FIGDIR", joinpath(@__DIR__, "..", "docs", "figs"))

# The prediction (BOOST_PREDICT), the linearized modes of the density frame
# (src/linear_modes.jl, docs/moving.tex app:moving) at an order: minimal (the ideal
# eigenvectors, the frequencies to first order: the prediction before 2026-11-30), first
# (eigenvectors and frequencies to first order), exact (the default, owner 2026-11-30), or
# both (first and exact, drawn together).
const PREDICT = Symbol(get(ENV, "BOOST_PREDICT", "exact"))
PREDICT in (:minimal, :first, :exact, :both) ||
    error("BOOST_PREDICT = $PREDICT: minimal, first, exact or both")
# the order of the main curve and of the fits (exact alone: the exact curve only)
const MAIN = PREDICT in (:minimal, :exact) ? PREDICT : :first

# sets: (label, directories pooled, v, colour); BOOST_GROUP = L12 (default) or L24; figures
# get the suffix
const GROUP = get(ENV, "BOOST_GROUP", "L12")
const SETS = GROUP == "L24" ?
             [("v=0", ["b24_v0"], 0.0, "C0"), ("v=0.6", ["b24_v0.6"], 0.6, "C1"),
              ("v=0.8", ["b24_v0.8"], 0.8, "C3")] :
             # the grid step (gridstep.tex), run with: julia ... $SCRATCH/sph/grid
             GROUP == "GRID" ?
             [("v=0", ["g_v0"], 0.0, "C0"), ("v=0.3", ["g_v0.3"], 0.3, "C2"),
              ("v=0.6", ["g_v0.6"], 0.6, "C1"),
              ("v=0.8", ["g_v0.8", "g_v0.8_long"], 0.8, "C3")] :
             # high statistics, $SCRATCH/sph/grid_stats
             GROUP == "GSTATS" ?
             [("v=0", ["gs_v0"], 0.0, "C0"), ("v=0.3", ["gs_v0.3"], 0.3, "C2"),
              ("v=0.6", ["gs_v0.6"], 0.6, "C1"),
              ("v=0.8", ["gs_v0.8"], 0.8, "C3")] :
             GROUP == "GSTATS24" ?
             [("v=0", ["gs24_v0"], 0.0, "C0"), ("v=0.6", ["gs24_v0.6"], 0.6, "C1"),
              ("v=0.8", ["gs24_v0.8"], 0.8, "C3")] :
             # particles with the C4 kernel, $SCRATCH/sph/kernel
             GROUP == "K4" ?
             [("v=0", ["k4_v0"], 0.0, "C0"), ("v=0.8", ["k4_v0.8"], 0.8, "C3")] :
             # commonkernel.tex, test 4: the stochastic step alone,
             # $SCRATCH/sph/commonkernel
             GROUP == "CKALONE" ?
             [("present v=0", ["ck_alone_p_v0"], 0.0, "C0"),
              ("common v=0", ["ck_alone_c_v0"], 0.0, "C2"),
              ("present v=0.8", ["ck_alone_p_v0.8"], 0.8, "C3"),
              ("common v=0.8", ["ck_alone_c_v0.8"], 0.8, "C1")] :
             # commonkernel.tex: the boost benchmark with SPH_DISSIPATION=common
             GROUP == "CK" ?
             [("v=0", ["ck_v0"], 0.0, "C0"), ("v=0.3", ["ck_v0.3"], 0.3, "C2"),
              ("v=0.6", ["ck_v0.6"], 0.6, "C1"),
              ("v=0.8", ["ck_v0.8"], 0.8, "C3")] :
             # commonkernel.tex: grid ideal step + one-kernel viscous step
             GROUP == "CKG" ?
             [("v=0", ["ckg_v0"], 0.0, "C0"), ("v=0.3", ["ckg_v0.3"], 0.3, "C2"),
              ("v=0.6", ["ckg_v0.6"], 0.6, "C1"),
              ("v=0.8", ["ckg_v0.8"], 0.8, "C3")] :
             # equilibrium_positions.tex: generalized leapfrog, HMC vs lattice start,
             # $SCRATCH/sph/hmc_dyn
             GROUP == "HD" ?
             [("GLF, HMC start v=0", ["hd_hmc_v0"], 0.0, "C0"),
              ("GLF, lattice v=0", ["hd_lat_v0"], 0.0, "C2"),
              ("DKD, HMC start v=0", ["hd_dkdhmc_v0"], 0.0, "C4"),
              ("DKD, lattice v=0", ["ck_v0"], 0.0, "C7"),
              ("GLF, HMC start v=0.8", ["hd_hmc_v0.8"], 0.8, "C3"),
              ("GLF, lattice v=0.8", ["hd_lat_v0.8"], 0.8, "C1"),
              ("DKD, HMC start v=0.8", ["hd_dkdhmc_v0.8"], 0.8, "C5"),
              ("DKD, lattice v=0.8", ["ck_v0.8"], 0.8, "C8")] :
             # equilibrium_positions.tex: GLF + HMC start, Liouville vs Einstein measure,
             # $SCRATCH/sph/hmc_dyn (hl_* linked from hmc_liou)
             GROUP == "HL" ?
             [("Einstein v=0", ["hd_hmc_v0"], 0.0, "C0"),
              ("Liouville v=0", ["hl_hmc_v0"], 0.0, "C2"),
              ("Einstein v=0.8", ["hd_hmc_v0.8"], 0.8, "C3"),
              ("Liouville v=0.8", ["hl_hmc_v0.8"], 0.8, "C1")] :
             # equilibrium_positions.tex: campaign hmc_liou2, the 2x2 with the Liouville
             # measure, 64 runs per cell, $SCRATCH/sph/hmc_liou2
             GROUP == "HL2" ?
             [("GLF, HMC start v=0", ["hl2_glf_hmc_v0"], 0.0, "C0"),
              ("GLF, lattice v=0", ["hl2_glf_lat_v0"], 0.0, "C2"),
              ("DKD, HMC start v=0", ["hl2_dkd_hmc_v0"], 0.0, "C4"),
              ("DKD, lattice v=0", ["hl2_dkd_lat_v0"], 0.0, "C7"),
              ("GLF, HMC start v=0.8", ["hl2_glf_hmc_v0.8"], 0.8, "C3"),
              ("GLF, lattice v=0.8", ["hl2_glf_lat_v0.8"], 0.8, "C1"),
              ("DKD, HMC start v=0.8", ["hl2_dkd_hmc_v0.8"], 0.8, "C5"),
              ("DKD, lattice v=0.8", ["hl2_dkd_lat_v0.8"], 0.8, "C8")] :
             # docs/hbya.tex: h/a = 2, kernels C2/C4/C6, $SCRATCH/sph/hbya
             GROUP == "HB2" ?
             [("C2 v=0", ["hb_wc2_ha2_v0"], 0.0, "C0"),
              ("C4 v=0", ["hb_wc4_ha2_v0"], 0.0, "C1"),
              ("C6 v=0", ["hb_wc6_ha2_v0"], 0.0, "C2"),
              ("C2 v=0.8", ["hb_wc2_ha2_v0.8"], 0.8, "C3"),
              ("C4 v=0.8", ["hb_wc4_ha2_v0.8"], 0.8, "C4")] :
             # docs/hbya.tex: h/a = 3, kernels C2/C4/C6, $SCRATCH/sph/hbya
             GROUP == "HB3" ?
             [("C2 v=0", ["hb_wc2_ha3_v0"], 0.0, "C0"),
              ("C4 v=0", ["hb_wc4_ha3_v0"], 0.0, "C1"),
              ("C6 v=0", ["hb_wc6_ha3_v0"], 0.0, "C2"),
              ("C2 v=0.8", ["hb_wc2_ha3_v0.8"], 0.8, "C3"),
              ("C4 v=0.8", ["hb_wc4_ha3_v0.8"], 0.8, "C4")] :
             # docs/hbya.tex: h/a = 4, kernels C2/C4/C6, $SCRATCH/sph/hbya
             GROUP == "HB4" ?
             [("C2 v=0", ["hb_wc2_ha4_v0"], 0.0, "C0"),
              ("C4 v=0", ["hb_wc4_ha4_v0"], 0.0, "C1"),
              ("C6 v=0", ["hb_wc6_ha4_v0"], 0.0, "C2"),
              ("C2 v=0.8", ["hb_wc2_ha4_v0.8"], 0.8, "C3"),
              ("C4 v=0.8", ["hb_wc4_ha4_v0.8"], 0.8, "C4")] :
             # inverse_moment.tex, stage 1: common vs moment, full step, L = 0.6,
             # $SCRATCH/sph/moment
             GROUP == "MO" ?
             [("common v=0", ["mo_full_c_v0"], 0.0, "C0"),
              ("moment v=0", ["mo_full_m_v0"], 0.0, "C1"),
              ("common v=0.8", ["mo_full_c_v0.8"], 0.8, "C3"),
              ("moment v=0.8", ["mo_full_m_v0.8"], 0.8, "C4")] :
             # campaign hastings_low: moment without/with SPH_HASTINGS, s_a = 12,
             # $SCRATCH/sph/hastings
             GROUP == "HS12" ?
             [("no Hastings v=0", ["hs12_nh_v0"], 0.0, "C0"),
              ("Hastings v=0", ["hs12_h_v0"], 0.0, "C1"),
              ("no Hastings v=0.8", ["hs12_nh_v0.8"], 0.8, "C3"),
              ("Hastings v=0.8", ["hs12_h_v0.8"], 0.8, "C4")] :
             # campaign hastings_low: moment without/with SPH_HASTINGS, s_a = 8,
             # $SCRATCH/sph/hastings
             GROUP == "HS8" ?
             [("no Hastings v=0", ["hs8_nh_v0"], 0.0, "C0"),
              ("Hastings v=0", ["hs8_h_v0"], 0.0, "C1"),
              ("no Hastings v=0.8", ["hs8_nh_v0.8"], 0.8, "C3"),
              ("Hastings v=0.8", ["hs8_h_v0.8"], 0.8, "C4")] :
             # campaign hastings_low: moment without/with SPH_HASTINGS, s_a = 4,
             # $SCRATCH/sph/hastings
             GROUP == "HS4" ?
             [("no Hastings v=0", ["hs4_nh_v0"], 0.0, "C0"),
              ("Hastings v=0", ["hs4_h_v0"], 0.0, "C1"),
              ("no Hastings v=0.8", ["hs4_nh_v0.8"], 0.8, "C3"),
              ("Hastings v=0.8", ["hs4_h_v0.8"], 0.8, "C4")] :
             # campaign hastings_split (split_dynamics.tex): moment + Hastings, tree against
             # SPH_RENORM=split, s_a = 16, $SCRATCH/sph/hastings_split
             GROUP == "SP16" ?
             [("tree v=0", ["hs16_tr_v0"], 0.0, "C0"),
              ("split v=0", ["hs16_sp_v0"], 0.0, "C1"),
              ("tree v=0.8", ["hs16_tr_v0.8"], 0.8, "C3"),
              ("split v=0.8", ["hs16_sp_v0.8"], 0.8, "C4")] :
             # the same at s_a = 54
             GROUP == "SP54" ?
             [("tree v=0", ["hs54_tr_v0"], 0.0, "C0"),
              ("split v=0", ["hs54_sp_v0"], 0.0, "C1"),
              ("tree v=0.8", ["hs54_tr_v0.8"], 0.8, "C3"),
              ("split v=0.8", ["hs54_sp_v0.8"], 0.8, "C4")] :
             # campaign hastings_compare (sscheme_plan.tex, G and K): split, split+ω, the
             # measure form, the measure form+ω; DIR = $SCRATCH/sph/hastings_compare
             GROUP in ("CMP16", "CMP54") ?
             (sa=GROUP[4:5];
              [("split v=0", ["hs$(sa)_sp_v0"], 0.0, "C0"),
               ("split+ω v=0", ["hs$(sa)_spw_v0"], 0.0, "C1"),
               ("S-scheme v=0", ["hs$(sa)_ssm_v0"], 0.0, "C2"),
               ("S-scheme+ω v=0", ["hs$(sa)_ssmw_v0"], 0.0, "C3"),
               ("split v=0.8", ["hs$(sa)_sp_v0.8"], 0.8, "C0"),
               ("split+ω v=0.8", ["hs$(sa)_spw_v0.8"], 0.8, "C1"),
               ("S-scheme v=0.8", ["hs$(sa)_ssm_v0.8"], 0.8, "C2"),
               ("S-scheme+ω v=0.8", ["hs$(sa)_ssmw_v0.8"], 0.8, "C3")]) :
             # hastings_compare, the exact form (sscheme_plan.tex, X6): split+ω against the
             # exact form+ω; DIR = $SCRATCH/sph/hastings_compare
             GROUP in ("XCMP16", "XCMP54") ?
             (sa=GROUP[5:6];
              [("split+ω v=0", ["hs$(sa)_spw_v0"], 0.0, "C1"),
               ("exact+ω v=0", ["hs$(sa)_ssxw_v0"], 0.0, "C4"),
               ("split+ω v=0.8", ["hs$(sa)_spw_v0.8"], 0.8, "C1"),
               ("exact+ω v=0.8", ["hs$(sa)_ssxw_v0.8"], 0.8, "C4")]) :
             # campaign hastings_kernel (kernel_dynamics.tex): the S-scheme+ω at the present code
             # for C2, C4 (h/a = 2), C4 at h/a = 3, and C4 without ω (the old ssmw is in other
             # units, T_scale = 1: group CMP16/54); DIR = $SCRATCH/sph/hastings_kernel
             GROUP in ("HK16", "HK54") ?
             (sa=GROUP[3:4];
              [(lab * " v=$v", [d * "_v$v"], parse(Float64, v), "C0")
               for v in ("0", "0.8")
               for (lab, d) in (("C2", "hs$(sa)_k2w"), ("C4", "hs$(sa)_k4w"),
                                ("C4 h/a=3", "hs$(sa)_k4h3w"), ("C4 no ω", "hs$(sa)_k4"))]) :
             # campaign damping_scan (split_dynamics.tex): tree at rest, η/s = 0.2
             # (hastings_bath), 1.0, none; DIR = $SCRATCH/sph/damping_scan
             GROUP in ("DS16", "DS54") ?
             (sa=GROUP[3:4];
              [("η/s=0.2", ["../hastings_bath/hs$(sa)_tr_v0"], 0.0, "C0"),
               ("η/s=1.0", ["ds$(sa)_e1"], 0.0, "C1"),
               ("no viscous step", ["ds$(sa)_nv"], 0.0, "C3")]) :
             # campaign cs13 (c_s² = 1/3, ζ/s = (η/s)/3, present code) against the hastings
             # runs at c_s² = 1/3; DIR = $SCRATCH/sph/cs13
             GROUP in ("CS16", "CS54") ?
             (sa=GROUP[3:4];
              [("now v=0", ["c13_$(sa)_v0"], 0.0, "C0"),
               ("hastings v=0", ["../hastings/hs$(sa)_h_v0"], 0.0, "C1"),
               ("now v=0.8", ["c13_$(sa)_v0.8"], 0.8, "C3"),
               ("hastings v=0.8", ["../hastings/hs$(sa)_h_v0.8"], 0.8, "C4")]) :
             # the c_s² = 1/3 runs of campaign hastings (moment + Hastings at rest) through
             # the present analysis; DIR = $SCRATCH/sph/hastings
             GROUP in ("OLD16", "OLD54") ?
             [("c²=1/3 η/s=0.2", ["hs$(GROUP[4:5])_h_v0"], 0.0, "C0")] :
             # campaign hastings (inverse_moment.tex, stage 2): moment without/with
             # SPH_HASTINGS, s_a = 16, $SCRATCH/sph/hastings
             GROUP == "HS16" ?
             [("no Hastings v=0", ["hs16_nh_v0"], 0.0, "C0"),
              ("Hastings v=0", ["hs16_h_v0"], 0.0, "C1"),
              ("no Hastings v=0.8", ["hs16_nh_v0.8"], 0.8, "C3"),
              ("Hastings v=0.8", ["hs16_h_v0.8"], 0.8, "C4")] :
             # campaign hastings (inverse_moment.tex, stage 2): moment without/with
             # SPH_HASTINGS, s_a = 54, $SCRATCH/sph/hastings
             GROUP == "HS54" ?
             [("no Hastings v=0", ["hs54_nh_v0"], 0.0, "C0"),
              ("Hastings v=0", ["hs54_h_v0"], 0.0, "C1"),
              ("no Hastings v=0.8", ["hs54_nh_v0.8"], 0.8, "C3"),
              ("Hastings v=0.8", ["hs54_h_v0.8"], 0.8, "C4")] :
             # campaign moment_a: v = 0.8, L = 0.6, 64 runs per scheme,
             # $SCRATCH/sph/moment_a
             GROUP == "MOA4" ?
             [("common v=0.8", ["moa_c_v0.8"], 0.8, "C3"),
              ("moment v=0.8", ["moa_m_v0.8"], 0.8, "C4")] :
             # campaign moment_b: L = 1.2, 32 runs per set, $SCRATCH/sph/moment_b
             GROUP == "MOB" ?
             [("common v=0", ["mob_c_v0"], 0.0, "C0"),
              ("moment v=0", ["mob_m_v0"], 0.0, "C1"),
              ("common v=0.8", ["mob_c_v0.8"], 0.8, "C3"),
              ("moment v=0.8", ["mob_m_v0.8"], 0.8, "C4")] :
             # the same, the stochastic step alone (SR_NOHAM=1)
             GROUP == "MOA" ?
             [("common v=0", ["mo_alone_c_v0"], 0.0, "C0"),
              ("moment v=0", ["mo_alone_m_v0"], 0.0, "C1"),
              ("common v=0.8", ["mo_alone_c_v0.8"], 0.8, "C3"),
              ("moment v=0.8", ["mo_alone_m_v0.8"], 0.8, "C4")] :
             # commonkernel.tex: grid + one kernel, high statistics, $SCRATCH/sph/ck_stats
             GROUP == "CKSTATS" ?
             [("v=0.3", ["cks_v0.3"], 0.3, "C2"), ("v=0.6", ["cks_v0.6"], 0.6, "C1")] :
             # particles from a Poisson start, $SCRATCH/sph/poisson
             GROUP == "POI" ?
             [("v=0", ["po_v0"], 0.0, "C0"), ("v=0.3", ["po_v0.3"], 0.3, "C2"),
              ("v=0.6", ["po_v0.6"], 0.6, "C1"),
              ("v=0.8", ["po_v0.8"], 0.8, "C3")] :
             GROUP == "GRID24" ?
             [("v=0", ["g24_v0"], 0.0, "C0"), ("v=0.6", ["g24_v0.6"], 0.6, "C1"),
              ("v=0.8", ["g24_v0.8"], 0.8, "C3")] :
             # ETA: the follow-up at η/s = 0.1, 0.4 and without the stochastic step (Γ/hydro
             # there is against η/s = 0.2)
             GROUP == "ETA" ?
             [("v=0 η/s=0.1", ["b_e01_v0E"], 0.0, "C0"),
              ("v=0.8 η/s=0.1", ["b_e01_v0.8"], 0.8, "C3"),
              ("v=0 η/s=0.4", ["b_e04_v0E"], 0.0, "C2"),
              ("v=0.8 η/s=0.4", ["b_e04_v0.8"], 0.8, "C1"),
              ("v=0 ideal", ["b_nv_v0E"], 0.0, "C4"),
              ("v=0.8 ideal", ["b_nv_v0.8"], 0.8, "C5")] :
             [("v=0", ["b_v0"], 0.0, "C0"), ("v=0.3", ["b_v0.3"], 0.3, "C2"),
              ("v=0.6", ["b_v0.6"], 0.6, "C1"),
              ("v=0.8", ["b_v0.8", "b_v0.8_long"], 0.8, "C3"),
              ("v=0.8, Δt/2", ["b_v0.8_dt2"], 0.8, "C4")]

# burn-in (BOOST_BURN): at least the slowest relaxation time
const T0BURN = parse(Float64, get(ENV, "BOOST_BURN", "5.0"))
const DTS = 0.05
const TAUMAX = 100.0
# with a burn-in other than 5 the figures get the suffix _burn<t>
const SUFFIX = (GROUP == "L12" ? "" : "_" * GROUP) *
               (T0BURN == 5.0 ? "" : "_burn$(round(Int, T0BURN))")

# The equation of state of the runs, e = (T/T_scale)^((1+c_s²)/c_s²), read from the first
# run of the group: c_s² = 1/3 for the runs before dimfix (8d50d04, e = T⁴), 1/2 after
# (conformal in d = 2).
#
# T_scale = 1 for the runs before the units (docs/units_plan.tex; files without the
# attribute); (3/2)^(1/3) after, s = T².
#
# The runs of one group must agree.
const CS2R = Ref(NaN)
const TSCALER = Ref(NaN)
function set_eos(cs, Ts)
    if isnan(CS2R[])
        CS2R[] = cs
        TSCALER[] = Ts
    else
        abs(cs - CS2R[]) < 1e-12 ||
            error("runs with different cs² in one group: $(CS2R[]), $cs")
        abs(Ts - TSCALER[]) < 1e-12 ||
            error("runs with different T_scale in one group: $(TSCALER[]), $Ts")
    end
end
mean_(v) = sum(v) / length(v)

# ── thermodynamics of the boosted conformal fluid (e = (T/T_scale)^n) ─────────────────
function Uof(θ)                     # θ = (−β⁰, β^x, β^y) → (ε, M_x, M_y)
    β0 = -θ[1]
    b = SVector(θ[2], θ[3])
    T = 1 / sqrt(β0^2 - dot(b, b))
    v = b / β0
    γ2 = 1 / (1 - dot(v, v))
    e = (T / TSCALER[])^((1 + CS2R[]) / CS2R[])
    p = CS2R[] * e
    w = e + p
    SVector(w * γ2 - p, w * γ2 * v[1], w * γ2 * v[2])
end
function chi(Trel, v)               # susceptibilities per unit volume
    γ = 1 / sqrt(1 - v^2)
    θ = SVector(-γ / Trel, γ * v / Trel, 0.0)
    J = zeros(3, 3)
    for j in 1:3
        d = 1e-6 * maximum(abs, θ)
        e = SVector{3}(i == j ? d : 0.0 for i in 1:3)
        J[:, j] = (Uof(θ + e) - Uof(θ - e)) / 2d
    end
    (J + J') / 2
end
# ideal fluxes F_j(U), U = (ε, M_x, M_y): F_j = (M_j, M_x v_j + p δ_jx, M_y v_j + p δ_jy)
function vel(U)                     # conformal: M = (ε + p) v, p = c_s²(ε − M·v); solve |v|
    ε = U[1]
    M = SVector(U[2], U[3])
    m = norm(M)
    m == 0 && return (zero(M), CS2R[] * ε)
    f(x) = (ε + CS2R[] * (ε - m * x)) * x - m
    lo, hi = 0.0, 1.0
    for _ in 1:200
        mid = (lo + hi) / 2
        if f(mid) > 0
            hi = mid
        else
            lo = mid
        end
    end
    x = (lo + hi) / 2
    (M / m * x, CS2R[] * (ε - m * x))
end
# The linearized modes at the bath (src/linear_modes.jl; docs/moving.tex app:moving): the
# conformal fluid of the runs, s = (1 + c_s²) e/T, η = (η/s) s, ζ = 0, d = 2, v along x.
function bath_modes(Trel, v, etas, k)
    e = (Trel / TSCALER[])^((1 + CS2R[]) / CS2R[])
    s = (1 + CS2R[]) * e / Trel
    return linear_modes(Trel, s, CS2R[], etas * s, 0.0, SVector(v, 0.0), SVector{2}(k))
end

# The frequencies and the eigenvectors δβ_n (in columns) of an order: :exact; :first, both
# to first order in the viscosity (the ideal frequencies with their first-order damping,
# Eq. mv:damp, and the eigenvectors with their first-order correction); :minimal, the same
# frequencies with the ideal eigenvectors (the zeroth order with the secular terms resummed;
# the prediction of this script before 2026-11-30).
function modes_of(m, order)
    order === :exact && return m.omega, m.beta
    order === :first && return m.omega1, m.beta1
    order === :minimal && return m.omega1, SMatrix{3,3,ComplexF64}(m.beta0)
    error("order = $order: :exact, :first or :minimal")
end

# The predicted C(k,τ) (3×3 per τ): δU(τ) = χ0 e^{−iMτ} χ0⁻¹ δU(0), so
# C(τ) = (χ0 R) e^{−iωτ} (χ0 R)⁻¹ χ, with R the eigenvectors δβ_n in columns.  It replaces
# the ideal eigenvectors of the flux Jacobian, which were right at zeroth order only.
function predict(Trel, v, etas, k, τs; order=:first)
    m = bath_modes(Trel, v, etas, k)
    ω, R = modes_of(m, order)
    χ = chi(Trel, v)
    RU = Matrix(m.chi0 * R)
    RUinv = inv(RU)
    pred = [RU * Diagonal(exp.(-im .* ω .* τ)) * RUinv * χ for τ in τs]
    return pred, χ, collect(ω)
end

# The left eigenvector ℓ of the shear mode in U = (E, M_x, M_y) and its frequency: the
# amplitude is c = ℓᵀ δU, with ℓ = δβ (the matrices are complex symmetric), so the
# projected correlator is ℓᵀ C(τ) ℓ*.
function shear_left(Trel, v, etas, k; order=:first)
    m = bath_modes(Trel, v, etas, k)
    ω, R = modes_of(m, order)
    n = mode_index(m, :shear)
    return R[:, n], ω[n]
end

# ── the state of the fluid, measured ─────────────────────────────────────────────────────
# The hydrodynamic prediction is made at the state the run actually has.
#
# Runs with SR_BATH=nominal (since 2026-11-23): the β^μ of the HMC start and the draw,
# recorded in [start] (T0, v0), which is the requested state.
#
# Earlier runs: the conserved totals (E, M) of the start (the run record <base>.toml,
# [start] E_total, M_total; the dynamics conserves them), divided by the box volume N·vol
# and inverted through the equation of state of the run (c_s² from the run) for (T_rel, v).
#
# The requested state (S0, SR_BOOST) is not used: the equilibrium start draws at the β^μ it
# finds and that need not be the requested one (hastings_split, LOG.md).
#
# Runs without the totals (before the run records): the set-up values (meta Trel, the boost
# of the run), flagged "set-up".
function measured_state(f)
    tf = replace(f, r"\.h5$" => ".toml")
    isfile(tf) || return nothing
    t = TOML.parsefile(tf)
    st = get(t, "start", Dict())
    haskey(st, "E_total") && haskey(st, "M_total") || return nothing
    # HMC start and draw at the requested β^μ (SR_BATH=nominal): the state is that bath
    if get(st, "bath", "") == "nominal"
        vb = st["v0"]
        return (Trel=st["T0"] / sqrt(1 - vb[1]^2 - vb[2]^2), v=vb[1], vy=vb[2], how="bath")
    end
    Vbox = t["sim"]["N"] * t["sim"]["vol"]
    U = SVector(st["E_total"] / Vbox, st["M_total"][1] / Vbox, st["M_total"][2] / Vbox)
    v, p = vel(U)
    er = p / CS2R[]
    (Trel=TSCALER[] * er^(CS2R[] / (1 + CS2R[])), v=v[1], vy=v[2], how="totals")
end
# ── measured correlators ─────────────────────────────────────────────────────────────────
function files(d)
    isdir(d) || return String[]
    [joinpath(d, f)
     for f in readdir(d) if endswith(f, ".h5") && startswith(f, "equilibrium_")]
end
# U_k(t) for one run and one wave vector index: (E, M_x, M_y) from (E, ML, MT)
function useries(rec, i)
    k = rec.ks[i]
    kh = k / norm(k)
    n = length(rec.t)
    E = [rec.E[s][i] for s in 1:n]
    ML = [rec.ML[s][i] for s in 1:n]
    MT = [rec.MT[s][i] for s in 1:n]
    Mx = kh[1] .* ML .- kh[2] .* MT
    My = kh[2] .* ML .+ kh[1] .* MT
    (E, Mx, My)
end
function corr_run(rec, i, NV; stride=nothing)
    t = rec.t
    dtr = t[2] - t[1]
    stride = something(stride, max(1, round(Int, DTS / dtr)))
    i0 = findfirst(>=(T0BURN), t)
    sel = i0:stride:length(t)
    us = [x[sel] for x in useries(rec, i)]
    n = length(sel)
    nl = min(round(Int, TAUMAX / (stride * dtr)), n ÷ 2)
    C = zeros(ComplexF64, 3, 3, nl + 1)
    for a in 1:3, b in 1:3, l in 0:nl
        s = 0.0im
        A = us[a]
        B = us[b]
        @inbounds for q in 1:(n - l)
            s += A[q+l] * conj(B[q])
        end
        C[a, b, l+1] = s / (n - l) / NV
    end
    (C, collect(0:nl) .* stride .* dtr)
end

# C(τ) on the uniform lag grid of spacing δ (from 0), at the lags τs: cubic (Catmull–Rom)
# interpolation in τ, elementwise
function interp_lags(C, δ, τs)
    n = size(C, 3)
    out = zeros(ComplexF64, size(C, 1), size(C, 2), length(τs))
    for (k, τ) in enumerate(τs)
        u = τ / δ
        i = clamp(floor(Int, u), 1, n - 3)
        s = u - i       # C[:, :, i+1] is at lag i δ; points i−1 … i+2
        w = (-s * (1 - s)^2 / 2, (2 - 5s^2 + 3s^3) / 2, s * (1 + 4s - 3s^2) / 2,
             -s^2 * (1 - s) / 2)
        if u < 1
            # the first interval: points 0, 1, 2 (quadratic)
            s = u
            w2 = ((1 - s) * (2 - s) / 2, s * (2 - s), s * (s - 1) / 2)
            out[:, :, k] = w2[1] .* C[:, :, 1] .+ w2[2] .* C[:, :, 2] .+ w2[3] .* C[:, :, 3]
        else
            out[:, :, k] = w[1] .* C[:, :, i] .+ w[2] .* C[:, :, i+1] .+
                           w[3] .* C[:, :, i+2] .+ w[4] .* C[:, :, i+3]
        end
    end
    out
end

function unwrap(p)
    q = copy(p)
    for i in 2:length(q)
        d = q[i] - q[i-1]
        q[i] -= 2π * round(d / 2π)
    end
    q
end

# jackknife over runs: f applied to the mean of all runs but one
function jack(f, Cs)
    n = length(Cs)
    tot = sum(Cs)
    vals = [f((tot - Cs[i]) / (n - 1)) for i in 1:n]
    m = sum(vals) / n
    (f(tot / n), sqrt((n - 1) / n * sum(abs2, vals .- m)))
end

res = Dict{String,Any}()
for (run, dirs, v, col) in SETS
    fs = vcat([files(joinpath(DIR, d)) for d in dirs]...)
    isempty(fs) && continue
    rs = [read_equilibrium(f) for f in fs]
    keep = [r.rec.energies && length(r.rec.t) > 1000 && get(r.meta, :complete, true)
            for r in rs]
    rs = rs[keep]
    fs = fs[keep]                    # complete runs only (not checkpoints of runs in progress)
    isempty(rs) && continue
    m = rs[1].meta
    set_eos(get(m, :cs2, 1 / 3), get(m, :T_scale, 1.0))
    ks = rs[1].rec.ks
    NV = m.N * m.V
    ipar = sort([i for i in eachindex(ks) if abs(ks[i][2]) < 1e-9 && ks[i][1] > 0];
                by=i -> ks[i][1])
    iperp = sort([i for i in eachindex(ks) if abs(ks[i][1]) < 1e-9 && ks[i][2] > 0];
                 by=i -> ks[i][2])
    C = Dict{Tuple{Symbol,Int},Any}()
    for (dir, idx) in ((:par, ipar), (:perp, iperp)),
        (j, i) in enumerate(idx[1:min(3, end)])

        per = [corr_run(r.rec, i, NV) for r in rs]
        # The runs of a set may have different time steps (the step is set at the start of
        # each run), hence different lag spacings.
        #
        # All runs go on the grid of the most common spacing; a run with another spacing is
        # correlated at every record and put on that grid by cubic interpolation.
        #
        # (Before 2026-11-26 the grid of the first run was used for all, which compressed or
        # stretched the time axis of every run with another step.)
        sp = [p[2][2] for p in per]
        Δ = argmax(x -> count(y -> abs(y - x) < 1e-9 * x, sp), sp)
        same = [abs(x - Δ) < 1e-9 * Δ for x in sp]
        if j == 1 && dir === :par && !all(same)
            println("  $run: $(count(!, same)) of $(length(rs)) runs with another lag spacing, interpolated onto Δτ = $(round(Δ, sigdigits = 4))")
        end
        for r in findall(!, same)
            Cf, τf = corr_run(rs[r].rec, i, NV; stride=1)
            nl = floor(Int, (τf[end] - τf[2]) / Δ)
            per[r] = (interp_lags(Cf, τf[2] - τf[1], (0:nl) .* Δ), collect(0:nl) .* Δ)
        end
        nl = minimum(size(p[1], 3) for p in per)
        Cs = [p[1][:, :, 1:nl] for p in per]
        C[(dir, j)] = (C=mean_(Cs), Cs=Cs, τ=collect(0:(nl - 1)) .* Δ, k=ks[i])
    end
    vreq = get(m, :boost, v)
    abs(vreq - v) < 1e-9 ||
        error("$run: SETS says v = $v, the runs were made with SR_BOOST = $vreq")
    sts = [measured_state(f) for f in fs]
    if all(!isnothing, sts) && length(sts) == length(rs)
        Trel = mean_([q.Trel for q in sts])
        vm = mean_([q.v for q in sts])
        how = join(unique(q.how for q in sts), "+")
        dT = sqrt(mean_([(q.Trel - Trel)^2 for q in sts]))
        dv = sqrt(mean_([(q.v - vm)^2 for q in sts]))
        if maximum(abs(q.vy) for q in sts) > 0.05
            @warn "$run: transverse velocity up to $(maximum(abs(q.vy) for q in sts))"
        end
    else
        Trel = m.Trel
        vm = v
        how = "set-up"
        dT = dv = NaN
    end
    ν = m.etas / Trel
    nk = minimum(length(r.KE) for r in rs)
    # entropy per particle, rest frame: S0 · vol, vol = a²√3/2 (hexagonal lattice)
    sa = srel0_of(m) * m.a^2 * sqrt(3) / 2
    res[run] = (; v=vm, vreq, col, C, lab=run * @sprintf(", s_a=%.0f", sa), sa, Trel, ν,
                etas=m.etas,
                how, Trel_setup=m.Trel, h=m.h, n=length(rs), t=rs[1].rec.t[end],
                KE=mean_([mean_(r.KE[(nk ÷ 2):nk]) for r in rs]),
                dH=mean_([r.H[nk] for r in rs]))
    @printf("%-15s SR_BOOST=%.1f  %2d runs  t=%.0f  state (%s): T_rel=%.1f±%.1f v=%.3f±%.3f  (set-up T_rel=%.1f)  KE(fluct)/(2VwT)=%.3f  ΔH/H=%+.2e\n",
            run, vreq, length(rs), res[run].t, how, Trel, dT, vm, dv, m.Trel, res[run].KE,
            res[run].dH)
end
runs = [s[1] for s in SETS if haskey(res, s[1])]
fitruns = filter(r -> !occursin("Δt", r), runs)      # the Δt/2 set: in the tables only
if isempty(runs)
    println("no complete runs yet")
    exit()
end
names = ("E", "M_x", "M_y")

# every figure carries the entropy per particle (rest frame), the temperature and the
# directory of the runs
const STAMP = "s_a = " * join(unique([@sprintf("%.0f", res[r].sa) for r in runs]), ", ") *
              " (rest frame),  T_rel = " *
              join(unique([@sprintf("%.1f", res[r].Trel) for r in runs]), ", ") *
              ",  runs: " * DIR
function savefig_s(path; kw...)
    gcf().text(0.995, 0.003, STAMP; ha="right", va="bottom", fontsize=8, color="0.3")
    return savefig(path; kw...)
end

# ── equal time ───────────────────────────────────────────────────────────────────────────
fig, axg = subplots(length(runs), 3; figsize=(15, 2.9 * length(runs)), squeeze=false)
println("equal time, C_AA(k,0)/χ_AA (smallest k):")
for (row, run) in enumerate(runs)
    r = res[run]
    χ = chi(r.Trel, r.v)
    for a in 1:3
        ax = axg[row, a]
        for (dir, mk) in ((:par, "o"), (:perp, "s"))
            js = sort([j for (d, j) in keys(r.C) if d === dir])
            kh = [norm(r.C[(dir, j)].k) * r.h for j in js] .+ (dir === :perp ? 0.008 : 0.0)
            # mean ± jackknife error over runs
            ye = [jack(C -> real(C[a, a, 1]) / χ[a, a], r.C[(dir, j)].Cs) for j in js]
            ax.errorbar(kh, first.(ye), last.(ye); fmt=mk * "-", color=r.col,
                        mfc=dir === :perp ? "none" : r.col, capsize=2,
                        label=dir === :par ? "k ∥ v" : "k ⊥ v")
        end
        ax.axhline(1; color="k", lw=0.5)
        ax.set_ylim(0.5, 1.5)
        row == length(runs) && ax.set_xlabel("kh")
        ax.set_title("$(r.lab):  C_$(names[a])$(names[a])(k,0) / χ"; fontsize=10)
        a == 1 && ax.legend(; fontsize=8)
    end
    for j in sort([j for (d, j) in keys(r.C) if d === :par])
        eq(dir, a) = jack(C -> real(C[a, a, 1]) / χ[a, a], r.C[(dir, j)].Cs)
        @printf("  %-15s kh=%.2f  k∥: %s   k⊥: %s\n", r.lab, norm(r.C[(:par, j)].k) * r.h,
                join([@sprintf("%s %.3f±%.3f", names[a], eq(:par, a)...) for a in 1:3],
                     "  "),
                join([@sprintf("%s %.3f±%.3f", names[a], eq(:perp, a)...) for a in 1:3],
                     "  "))
    end
end
tight_layout()
savefig_s(joinpath(FIGD, "boost_static" * SUFFIX * ".png"); dpi=100)
close()

# ── dynamics: one figure per (direction, component) family ───────────────────────────────
function panel!(ax, r, dir, a, b; part=real, j=1, tmax=60.0)
    c = r.C[(dir, j)]
    it = findall(<=(tmax), c.τ)
    τ = c.τ[it]
    y = part.(c.C[a, b, it]) ./ real(c.C[a, b, 1])
    ax.plot(τ, y; color=r.col, lw=1.3, label="measured")
    if PREDICT !== :exact
        pred, χ, _ = predict(r.Trel, r.v, r.etas, c.k, τ; order=MAIN)
        yp = [part(p[a, b]) for p in pred] ./ χ[a, b]
        lab = PREDICT === :both ? "hydrodynamics, first order" : "hydrodynamics, $MAIN"
        ax.plot(τ, yp; color="k", lw=0.9, ls="--", label=lab)
    end
    if PREDICT in (:exact, :both)
        pred, χ, _ = predict(r.Trel, r.v, r.etas, c.k, τ; order=:exact)
        yp = [part(p[a, b]) for p in pred] ./ χ[a, b]
        ax.plot(τ, yp; color="C3", lw=1.1, ls=":", label="hydrodynamics, exact")
    end
end
for (fname, specs) in (("boost_shear",
                        [(:par, 3, 3, real, "Re C_yy, k ∥ v (advected shear)", 80.0),
                         (:par, 3, 3, imag, "Im C_yy, k ∥ v", 80.0)]),
                       ("boost_par",
                        [(:par, 2, 2, real, "Re C_xx, k ∥ v (sound along the flow)", 15.0),
                         (:par, 1, 1, real, "Re C_EE, k ∥ v", 15.0)]),
                       ("boost_perp",
                        [(:perp, 3, 3, real, "Re C_yy, k ⊥ v (sound across the flow)", 15.0),
                         (:perp, 2, 2, real, "Re C_xx, k ⊥ v (shear + sound)", 80.0)]))
    fig, axg = subplots(length(fitruns), 2; figsize=(15, 3.0 * length(fitruns)),
                        squeeze=false)
    for (row, run) in enumerate(fitruns),
        (col, (dir, a, b, part, title, tmax)) in enumerate(specs)

        ax = axg[row, col]
        panel!(ax, res[run], dir, a, b; part, tmax)
        k = res[run].C[(dir, 1)].k
        ax.set_title(res[run].lab * ":  " * title *
                     @sprintf(",  kh = %.2f", norm(k) * res[run].h); fontsize=10)
        ax.axhline(0; color="k", lw=0.5)
        ax.set_ylim(-1.1, 1.1)
        row == length(fitruns) && ax.set_xlabel("τ")
        row == 1 && col == 1 && ax.legend(; fontsize=8, loc="lower left")
    end
    tight_layout()
    savefig_s(joinpath(FIGD, fname * SUFFIX * ".png"); dpi=100)
    close()
end

# ── method comparisons (HD, HL) ──────────────────────────────────────────────────────────
# one figure per correlator type, one panel per method, as in boost.tex
if GROUP in
   ("HD", "HL", "HL2", "HB2", "HB3", "HB4", "MO", "MOA", "MOA4", "MOB", "HS16", "HS54",
    "HS12", "HS8", "HS4", "SP16", "SP54", "DS16", "DS54", "OLD16", "OLD54", "CS16", "CS54",
    "CMP16", "CMP54", "XCMP16", "XCMP54", "HK16", "HK54")
    # equal time: rows E, M_x, M_y; columns (v, direction); the methods overlaid, jackknife
    # errors
    cols = [(v, dir) for v in sort(unique(res[r].vreq for r in runs))
            for dir in (:par, :perp)]
    # the same colour for a method at every v, one key
    method(run) = replace(run, r" v=[0-9.]+" => "")
    meths = unique(method.(runs))
    mcol = Dict(m => "C$(i-1)" for (i, m) in enumerate(meths))
    fig, axg = subplots(3, length(cols); figsize=(4.2 * length(cols), 9.5), squeeze=false)
    for (ci, (v, dir)) in enumerate(cols), a in 1:3
        ax = axg[a, ci]
        rv = [r for r in runs if res[r].vreq == v]
        for (m, run) in enumerate(rv)
            r = res[run]
            χ = chi(r.Trel, r.v)
            js = sort([j for (d, j) in keys(r.C) if d === dir])
            kh = [norm(r.C[(dir, j)].k) * r.h for j in js] .+
                 0.012 * (m - (length(rv) + 1) / 2)
            ye = [jack(C -> real(C[a, a, 1]) / χ[a, a], r.C[(dir, j)].Cs) for j in js]
            ax.errorbar(kh, first.(ye), last.(ye); fmt="o-", ms=4, color=mcol[method(run)],
                        capsize=2, lw=1,
                        label=method(run))
        end
        ax.axhline(1; color="k", lw=0.5)
        ax.set_ylim(0.5, 1.5)
        ax.set_title(@sprintf("SR_BOOST = %.1f, k %s v:  C_%s%s(k,0)/χ(measured state)", v,
                              dir === :par ? "∥" : "⊥", names[a], names[a]); fontsize=10)
        a == 3 && ax.set_xlabel("kh")
    end
    h, l = axg[1, 1].get_legend_handles_labels()
    fig.legend(h, l; loc="upper center", ncol=length(meths), fontsize=10, frameon=false)
    tight_layout(; rect=(0, 0, 1, 0.96))
    savefig_s(joinpath(FIGD, "boost_equaltime" * SUFFIX * ".png"); dpi=100)
    close()

    # dynamics: the correlators of boost.tex, one figure each, the methods as panels
    types = [("shear", :par, 3, 3, real, "Re C_yy, k ∥ v (advected shear)", 80.0,
              (0.0, 0.8)),
             ("soundpar", :par, 2, 2, real, "Re C_xx, k ∥ v (sound along the flow)", 15.0,
              (0.0, 0.8)),
             ("EEpar", :par, 1, 1, real, "Re C_EE, k ∥ v", 15.0, (0.8,)),
             ("soundperp", :perp, 3, 3, real, "Re C_yy, k ⊥ v (sound across the flow)",
              15.0, (0.8,)),
             ("shearperp", :perp, 2, 2, real, "Re C_xx, k ⊥ v (shear + sound)", 80.0,
              (0.8,))]
    for (tag, dir, a, b, part, title, tmax, vs) in types, v in vs
        rv = [r for r in runs if res[r].vreq == v]
        isempty(rv) && continue
        nc = min(2, length(rv))
        nr = cld(length(rv), nc)
        fig, axg = subplots(nr, nc; figsize=(7.2 * nc, 3.1 * nr), squeeze=false)
        for (m, run) in enumerate(rv)
            ax = axg[(m - 1) ÷ nc + 1, (m - 1) % nc + 1]
            r = res[run]
            panel!(ax, r, dir, a, b; part, tmax)
            k = r.C[(dir, 1)].k
            ax.set_title(r.lab * ":  " * title * @sprintf(",  kh = %.2f", norm(k) * r.h);
                         fontsize=9)
            ax.axhline(0; color="k", lw=0.5)
            ax.set_ylim(-1.1, 1.1)
            ax.set_xlabel("τ")
            m == 1 && ax.legend(; fontsize=8, loc="lower left")
        end
        tight_layout()
        savefig_s(joinpath(FIGD, "boost_" * tag * "_v" * string(v) * SUFFIX * ".png");
                  dpi=100)
        close()
    end
end

# BOOST_NOFIT=1: the correlator figures only, no fits
if get(ENV, "BOOST_NOFIT", "0") == "1"
    println("BOOST_NOFIT=1: stopping before the fits")
    exit()
end

# ── fits of the shear modes: C ≈ A e^{−iΩτ − Γτ} on the early part ────────────────────────
println("shear modes (two smallest k): fitted Ω/k and Γ against hydrodynamics")
fit = Dict{String,Any}()
# the projected correlator, the fit and the nominal mode, for the figure boost_shearfit
curves = Dict{String,Any}()
for run in runs
    r = res[run]
    out = []
    for j in 1:2, (dir, a) in ((:par, 3), (:perp, 2))
        haskey(r.C, (dir, j)) || continue
        c = r.C[(dir, j)]
        k = norm(c.k)
        function sl(x, z)
            xm = mean_(x)
            return sum((x .- xm) .* (z .- mean_(z))) / sum(abs2, x .- xm)
        end

        # project on the shear mode, ℓ C(τ) ℓᵀ with ℓ the left eigenvector of K (across the
        # flow C_xx alone also carries sound when v ≠ 0); fit window from the full mean
        # (|C/C0| > 0.25), then the same window for every jackknife sample
        ℓ, ω1 = shear_left(r.Trel, r.v, r.etas, c.k; order=MAIN)
        proj(C) = [transpose(ℓ) * C[:, :, i] * conj(ℓ) for i in axes(C, 3)]
        y0 = proj(c.C) ./ proj(c.C)[1]
        iend = findfirst(i -> abs(y0[i]) < 0.25, eachindex(y0))
        it = 2:(iend === nothing ? length(y0) : iend - 1)
        τ = c.τ[it]
        function fΩ(C)
            P = proj(C)
            y = P[it] ./ P[1]
            return -sl(τ, unwrap(angle.(y)))
        end
        function fΓ(C)
            P = proj(C)
            y = P[it] ./ P[1]
            return -sl(τ, log.(abs.(y)))
        end

        Ω, dΩ = jack(fΩ, c.Cs)
        Γ, dΓ = jack(fΓ, c.Cs)
        # the first order: Γ = νk²/γ³ along the flow, νk²/γ transverse to it (Eq. mv:damp)
        Γth = -imag(ω1)
        Ωth = real(ω1)
        j == 1 && push!(out, (; dir, Ω, Γ, dΩ, dΓ, Ωth, Γth, k))
        if j == 1
            ωn = PREDICT in (:exact, :both) ?
                 shear_left(r.Trel, r.v, r.etas, c.k; order=:exact)[2] : ω1
            push!(get!(curves, run, []), (; dir, τ=c.τ, y=y0, Ω, Γ, ωn, τw=τ[end], k))
        end
        @printf("  %-15s kh=%.2f %-4s  Ω/k = %+.3f±%.3f (hydro %+.3f)   Γ/hydro = %.2f±%.2f   window τ ≤ %.1f\n",
                r.lab, k * r.h, dir,
                Ω / k, dΩ / k, Ωth / k, Γ / Γth, dΓ / Γth, τ[end])

        # the exact shear mode: its projection ℓ = δβ (the transpose of the right
        # eigenvector) and its damping, in the same window
        if PREDICT in (:exact, :both)
            ℓx, ωx = shear_left(r.Trel, r.v, r.etas, c.k; order=:exact)
            projx(C) = [transpose(ℓx) * C[:, :, i] * conj(ℓx) for i in axes(C, 3)]
            function fΓx(C)
                P = projx(C)
                y = P[it] ./ P[1]
                return -sl(τ, log.(abs.(y)))
            end
            Γx, dΓx = jack(fΓx, c.Cs)
            @printf("  %-15s kh=%.2f %-4s  exact: Γ_exact/first = %.3f   the exact projection: Γ/Γ_exact = %.2f±%.2f\n",
                    r.lab, k * r.h, dir, -imag(ωx) / Γth, Γx / -imag(ωx), dΓx / -imag(ωx))
        end
    end
    fit[run] = out
end

# the shear mode at the smallest k: the projected correlator, the fit A e^{−iΩτ−Γτ}
# (A = 1; its window shaded) and the nominal mode e^{−iωτ} of hydrodynamics
let rr = [run for run in runs if haskey(curves, run)]
    fig, axg = subplots(length(rr), 2; figsize=(13, 2.6 * length(rr)), squeeze=false)
    for (i, run) in enumerate(rr), cv in curves[run]
        ax = axg[i, cv.dir == :par ? 1 : 2]
        Γn = -imag(cv.ωn)
        τmax = min(cv.τ[end], 4 / max(Γn, cv.Γ / 4))
        sel = cv.τ .<= τmax
        τs = cv.τ[sel]
        ax.axvspan(0, cv.τw; color="0.9")
        ax.plot(τs, real.(cv.y[sel]), "C0-"; lw=1.2, label="measured (shear projection)")
        ax.plot(τs, real.(exp.(-im * cv.Ω .* τs .- cv.Γ .* τs)), "k--"; lw=1,
                label=@sprintf("fit: Γ = %.3g", cv.Γ))
        ax.plot(τs, real.(exp.(-im * cv.ωn .* τs)), "C3:"; lw=1.2,
                label=@sprintf("hydrodynamics (%s): Γ = %.3g", PREDICT == :first ? "first" : "exact", Γn))
        ax.axhline(0; color="k", lw=0.5)
        ax.set_ylim(-1.05, 1.05)
        dl = cv.dir == :par ? "k ∥ v" : "k ⊥ v"
        ax.set_title(@sprintf("%s:  Re C_shear(k,τ)/C(k,0),  %s,  kh = %.2f", run, dl,
                              cv.k * res[run].h); fontsize=9)
        ax.legend(fontsize=7, loc="upper right")
        i == length(rr) && ax.set_xlabel("τ")
    end
    tight_layout()
    savefig_s(joinpath(FIGD, "boost_shearfit" * SUFFIX * ".png"); dpi=90)
    close()
end

# ── the phase of the sound modes ─────────────────────────────────────────────────────────
# The frequency from the zero crossings of the normalized correlator, against the same of
# hydrodynamics.
#
# ω = π / (mean spacing of the zero crossings) over the first NZ crossings (τ ≤ 15), the
# measured and the hydrodynamic curve on the same τ grid.
#
# The ratio ω/ω_hydro is the sound speed (Doppler-shifted along the flow) of the dynamics
# over that of the equation of state at the bath.
function zero_omega(τ, y; nz=6)
    zs = Float64[]
    for i in 1:(length(y) - 1)
        if y[i] * y[i+1] < 0
            push!(zs, τ[i] - y[i] * (τ[i+1] - τ[i]) / (y[i+1] - y[i]))
        end
        length(zs) == nz && break
    end
    length(zs) < 2 && return NaN
    return π * (length(zs) - 1) / (zs[end] - zs[1])
end
println("sound modes (smallest k): ω from the zero crossings of the correlator, over hydrodynamics (the same estimator on the hydrodynamic curve)")
for run in runs
    r = res[run]
    for (dir, a, lab) in
        ((:par, 2, "Re C_xx k∥"), (:par, 1, "Re C_EE k∥"), (:perp, 3, "Re C_yy k⊥"))
        (dir === :perp || a == 1) && r.v < 0.1 && continue
        haskey(r.C, (dir, 1)) || continue
        c = r.C[(dir, 1)]
        it = findall(<=(15.0), c.τ)
        τ = c.τ[it]
        pred, χ, _ = predict(r.Trel, r.v, r.etas, c.k, τ; order=MAIN)
        ωh = zero_omega(τ, [real(p[a, a]) for p in pred] ./ χ[a, a])
        ω, dω = jack(C -> zero_omega(τ, real.(C[a, a, it]) ./ real(C[a, a, 1])), c.Cs)
        @printf("  %-15s %-11s kh=%.2f  ω/ω_hydro = %.4f ± %.4f   (ω_hydro/k = %.4f)\n",
                r.lab, lab, norm(c.k) * r.h, ω / ωh, dω / ωh, ωh / norm(c.k))
        if PREDICT in (:exact, :both)
            predx, _, _ = predict(r.Trel, r.v, r.etas, c.k, τ; order=:exact)
            ωx = zero_omega(τ, [real(p[a, a]) for p in predx] ./ χ[a, a])
            @printf("  %-15s %-11s kh=%.2f  exact: ω/ω_exact = %.4f ± %.4f   (ω_exact/ω_first = %.4f)\n",
                    r.lab, lab, norm(c.k) * r.h, ω / ωx, dω / ωx, ωx / ωh)
        end
    end
end

fig, axs = subplots(1, 2; figsize=(13, 4.8))
# one colour per method (comparison groups), shifted in v
fmethod(run) = replace(run, r" v=[0-9.]+" => "")
fmeths = unique(fmethod.(fitruns))
for (mi, m) in enumerate(fmeths)
    rr = [r for r in fitruns if fmethod(r) == m]
    vs = [res[r].v for r in rr] .+ 0.012 * (mi - (length(fmeths) + 1) / 2)
    lab(s) = length(fmeths) > 1 ? "$m: $s" : s
    col = length(fmeths) > 1 ? "C$(mi-1)" : "C0"
    axs[1].errorbar(vs, [fit[r][1].Ω / fit[r][1].k for r in rr];
                    yerr=[fit[r][1].dΩ / fit[r][1].k for r in rr], fmt="o", ms=8, color=col,
                    label=lab("k ∥ v"))
    axs[2].errorbar(vs, [fit[r][1].Γ / fit[r][1].Γth for r in rr];
                    yerr=[fit[r][1].dΓ / fit[r][1].Γth for r in rr], fmt="o", ms=8,
                    color=col, capsize=2, label=lab("k ∥ v, against νk²/γ³"))
    axs[2].errorbar(vs .+ 0.004, [fit[r][2].Γ / fit[r][2].Γth for r in rr];
                    yerr=[fit[r][2].dΓ / fit[r][2].Γth for r in rr], fmt="s", ms=8,
                    color=col, mfc="none", capsize=2, label=lab("k ⊥ v, against νk²/γ"))
end
axs[1].plot([0, 0.85], [0, 0.85], "k:"; label="Ω/k = v")
axs[1].set_xlabel("v")
axs[1].set_ylabel("advection speed Ω/k of the shear mode")
axs[1].legend(; fontsize=8)

axs[2].axhline(1; color="k", lw=0.5)
axs[2].set_xlabel("v")
axs[2].set_ylabel("Γ / hydrodynamics (smallest k)")
axs[2].legend(; fontsize=8)

tight_layout()
savefig_s(joinpath(FIGD, "boost_fit" * SUFFIX * ".png"); dpi=100)
close()

# the same damping, not as a ratio: the fitted Γ (filled, errors) and the hydrodynamic Γ
# (horizontal bar, same colour) at the smallest k, along and transverse to the flow
fig, axs = subplots(1, 2; figsize=(13, 4.8), sharey=true)
for (mi, m) in enumerate(fmeths)
    rr = [r for r in fitruns if fmethod(r) == m]
    vs = [res[r].v for r in rr] .+ 0.025 * (mi - (length(fmeths) + 1) / 2)
    col = length(fmeths) > 1 ? "C$(mi-1)" : "C0"
    for (ia, (j, mk)) in enumerate(((1, "o"), (2, "s")))
        axs[ia].errorbar(vs, [fit[r][j].Γ for r in rr]; yerr=[fit[r][j].dΓ for r in rr],
                         fmt=mk, ms=8, color=col, capsize=2, label="$m: fit")
        axs[ia].plot(vs, [fit[r][j].Γth for r in rr], "_"; ms=18, mew=2.5, color=col,
                     label="$m: hydrodynamics")
    end
end
for (ia, s) in enumerate(("k ∥ v (hydro νk²/γ³)", "k ⊥ v (hydro νk²/γ)"))
    axs[ia].set_xlabel("v")
    axs[ia].set_title("shear mode, smallest k: " * s; fontsize=10)
    axs[ia].set_ylim(bottom=0)
end
axs[1].set_ylabel("Γ")
axs[1].legend(; fontsize=7, ncol=2)
tight_layout()
savefig_s(joinpath(FIGD, "boost_gamma" * SUFFIX * ".png"); dpi=100)
close()
println("figures written to $FIGD")
