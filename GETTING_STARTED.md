# Getting started

Everything you change stays on your own computer until you push, so feel free
to experiment.

## Layout

- `src/`: the library. Shared code we keep.
- `examples/`: physics runs (sound waves, shear waves, Gaussian pulse,
  stochastic background). These are the scripts to run and play with.
- `test/`: checks that pass or fail.
- `docs/`: the notes behind the code: `volume_n.pdf` (the Hamiltonian), `inverse_moment.pdf` (the viscous
  step), `stochastic.pdf` (the stochastic step), `equilibrium_positions.pdf` (the measure, hybrid Monte Carlo),
  `renorm3.pdf` and `sscheme_plan.pdf` (the renormalization), `focus_plan.pdf` (what the code keeps; the
  removed options are in the git tag `pre-prune`).

## Setup (once)

You need Julia 1.12 and a Python with matplotlib (used by PyPlot).

```sh
git clone https://github.com/derek-teaney/stochastic-sph.git
cd stochastic-sph
julia --project -e 'using Pkg; Pkg.instantiate()'
```

## Play

Make a scratch branch so you can throw everything away afterwards:

```sh
git switch -c play
cd examples
julia --project sound.jl 1.0 3.0 2 1 2    # a damped sound wave: L h/a nx ny periods
julia --project gaussian.jl 1.0 2.0 1.0   # a Gaussian blob: L h/a t_end
```

`sound.jl` and `gaussian.jl` write their figures and run record to the directory you run
from; their headers list the settings (η/s, ζ/s, c_s², the dimension, …), e.g.
`SR_ETAHAT=0.07 julia --project sound.jl 1.0 3.0 2 1 2` (η/s = c_s η̂ = 0.05 in 2D).
You can edit anything, including `src/`.

`--project` makes Julia use the package versions pinned in the repository.
The scripts find `src/` relative to their own location, so they work from any
directory.

## When you're done

To discard everything:

```sh
git restore .            # undo edits to tracked files
git switch main
git branch -D play
```

To keep something, commit it on your branch and tell us. If it should go into
the repository, open a pull request.

## Tips

- Running inside one Julia session avoids recompiling every time. Install
  [Revise](https://github.com/timholy/Revise.jl) in your global environment,
  start `julia --project`, then `using Revise` and
  `includet("examples/testsound_viscous.jl")`. Edits to that script are then
  picked up when you run it again.
- Before `git pull` on `main`, put any uncommitted edits aside with `git stash`.
