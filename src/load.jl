# load.jl — the library, the module StochSPH (docs/module_plan.tex).  A script does
#     isdefined(Main, :StochSPH) || include(joinpath(@__DIR__, "..", "src", "load.jl"))
#     using .StochSPH
# (the guard: a second include would replace the module, and objects made with the old one
# would no longer match its types).
#
# The module is included at run time, not precompiled: the settings read at load time
# (SPLIT, SSCHEME, GLF_TOL, …) come from the environment of the run.
#
# The export list is the public interface (docs/module_plan.tex, Table I); a test of an
# internal names it StochSPH.f.
module StochSPH

for f in
    ("settings", "gravity", "sph", "celllist", "ideal", "pointwise", "positional",
     "renorm_split", "sscheme_exact", "sscheme", "viscous", "setup", "rng", "stochastic",
     "measure", "start", "hmc", "monitor", "runinfo", "run", "linear_modes")
    include(joinpath(@__DIR__, "$f.jl"))
end

# inputs
export setting
# the fluid
export SimParams, Particle, AbstractEOS, conformal_eos, constant_cs2_eos, pressure, cs2, Trel,
       srel, e_of_srel, trel_of_srel, eta_by_s,
       zeta_by_s, default_phys_dim, minimum_image, kernel_W, run_fluid, srel_of_trel, g_eff,
       eta_hat, zeta_hat, noise_ratio, loop_shear, run_numbers, print_numbers
# geometry
export CellList2D, rebuild_cell_list!
# the background (gravity.jl)
export AbstractGravity, NoGravity, NewtonianGravity, FieldMode, static_lapse, static_shift, lapse,
       total_energy, energy_rate, hydrostatic_entropy
# set-up
export setup_ic, setup_gaussian, setup_shear_wave, update_state!, plot_slice
# particle state
export particle_volumes!, update_thermodynamics!, particle_energy, particle_entropy,
       entropy_of, eos_from_energy
# ideal step
export compute_dt, leapfrog_step!, LeapfrogFailure
# stochastic step
export stochastic_step!, StochOptions, StochCache, make_phys_rng, guards, reset_guards!
# the random numbers
export rng_stream, rng_streams, stream_seed, stream_list
# deterministic viscous step
export viscous_step!, generic_step!
# the start
export target_state, setup_fluid, start_run!, cold_start!, hot_start!, hmc_start!,
       start_streams, equilibrium_init!, cold_totals, HMCTarget, hmc_equilibrate!,
       hmc_measure!
# a run
export RunState, strang_loop!, resume_run, checkpoint!, save_checkpoint, record_state!,
       run_series, write_run_h5
# records
export Recorder, ParticleRecorder, record!, box_wavevectors, write_equilibrium_h5,
       read_equilibrium, write_record, provenance
# the linearized modes of a uniform fluid (linear_modes.jl)
export LinearModes, linear_modes, linear_matrices, mode_index, mode_beta, mode_omega,
       mode_densities,
       mode_amplitude, state_of_beta, beta_of_state
# analysis
export shell_correlators, relspread, autocorr, binned_mean, fit_oscillator, srel0_of,
       energy_pressure, state_from_beta
# diagnostics
export StepMonitor, report, print_summary, monitor_summary, observe_particles!,
       split_counts, reset_split_counts!, sscheme_counts,
       reset_sscheme_counts!, sscheme_faillog

end
