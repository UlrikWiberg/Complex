# Evolving Adaptive Epidemic Interventions under a Fixed Budget

Course project in Complex Systems Modelling and Digital Evolution.
Authors: Ulrik Wiberg, Jan Luis Aragon Ferrer

## Overview

A spatial agent-based epidemic model (200 agents moving as random walkers in a continuous 2D world) is combined with an evolutionary algorithm (EA). The research question is:

> Under an identical fixed intervention budget B, can an EA discover an adaptive, locally triggered intervention policy that reduces the peak number of infections and the total outbreak size more effectively than a non-targeted baseline?

- **Model:** six disease states (Susceptible, Asymptomatic, Symptomatic, Critical, Dead, Recovered). Agents restricted by the policy are marked as quarantined.
- **Policy:** an agent slows down to `R_speed · v0` when more than `T_local` infectious agents are within its observation radius.
- **Budget:** B is the total number of restricted agent-steps, enforced as a hard cap.
- **Evolution:** the EA optimises the genome `(T_local, R_speed)`.
- **Baseline:** a random, non-targeted restriction that uses the same budget. A no-intervention run is the reference.

See the report for the full model description, experiments and results: Evolutionary Optimization of Adaptive Epidemic Interventions Under a Fixed Budget: An Agent-Based Approach.

## Files

| File | Purpose |
|---|---|
| `epidemic_ea.py` | The model (`simulate`), the policies, the baseline and the EA |
| `plot_demo.py` | Runs one simulation and plots the spatial snapshot, state curves and stacked plot |
| `run_experiments.py` | Runs the EA, the held-out evaluation and the parameter grid, and makes the main figures |
| `extra_experiments.py` | Follow-up experiments: baseline strength, budget sensitivity and observation assumption |

## Requirements

Python 3.13.17 with `numpy` and `matplotlib`:

```
pip install numpy matplotlib
```

## How to run

Run the commands in this order from the project folder.

**1. Single simulation (quick test)**

```
python plot_demo.py none
python plot_demo.py baseline
python plot_demo.py adaptive 2 0.1
```

The last command takes `T_local` and `R_speed`. Each command saves `demo_<policy>.png`.

**2. Main experiment**

```
python run_experiments.py --runs 3 --gens 20 --pop 16 --seeds 4 --jobs 8
```

Set `--jobs` to your number of CPU cores. This runs three independent EA runs, evaluates the results on 50 unseen seeds, and computes an 11 × 11 parameter grid. Results are saved to `results.pkl`, and the figures are `fig_fitness.png`, `fig_boxplots.png`, `fig_heatmap.png` and `fig_best_policy.png`.

Other options:
- `python run_experiments.py --quick` runs a tiny test version.
- `python run_experiments.py --plot-only` redraws the figures from `results.pkl`.

**3. Follow-up experiments** (needs `results.pkl` from step 2)

```
python extra_experiments.py --jobs 8
```

This uses the best genome of EA run 1. To use another genome, add `--genome T_local R_speed`. It prints result tables and saves `fig_baseline_strength.png`, `fig_budget.png`, `fig_observation.png` and `extra_results.pkl`.

Approximate runtime on an 8-core laptop: 5-8 minutes.

## Reproducibility

Every simulation takes an explicit random seed. The EA runs use seeds 0, 1 and 2, and the evaluations use fixed, separate seed ranges that are never used during evolution. Running the commands above with the same settings should reproduce the reported results. If you change the number of runs, generations or population size, the results will change.

## Settings used in the report

200 agents, world size 60, 300 steps, budget B = 18000 restricted agent-steps. All model parameters are defined in the `Params` class in `epidemic_ea.py`.

## Credits and contribution

- The model is structured after the PyCX framework (initialise, update, observe) and the approach to agent-based modelling in Sayama, *Introduction to the Modeling and Analysis of Complex Systems*. The PyCX graphical interface is not used.
- Our own contribution: the extension to six disease states with a quarantine flag, the hard agent-step budget, the non-targeted baseline, the evolutionary algorithm for the adaptive policy, and the experiments and analysis.

Sayama, H. (2015). Introduction to the modeling and analysis of complex systems. Open SUNY Textbooks. https://anvari.net/5_SA/Complex%20Systems/Modeling%20Complex%20Systems.pdf

Sayama, H. (2013). PyCX: A Python-based simulation code repository for complex systems education. Complex Adaptive Systems Modeling, 1, Article 2. https://doi.org/10.1186/2194-3206-1-2

Eshelman, L. J., & Schaffer, J. D. (1993). Real-coded genetic algorithms and interval schemata. In *Foundations of Genetic Algorithms 2*. https://doi.org/10.1016/B978-0-08-094832-4.50018-0

Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics*, 7(1), 1-26. https://doi.org/10.1214/aos/1176344552

SciPy Community. `scipy.stats.bootstrap` documentation, including the `paired` resampling option. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html


