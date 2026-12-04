"""
Runs the experiments and makes the result figures.

  python run_experiments.py                       # full run (slow, see below)
  python run_experiments.py --quick               # tiny test run (~2 min)
  python run_experiments.py --plot-only           # re-draw figures from saved results.pkl

Steps: (1) several independent EA runs, (2) held-out evaluation of
none / baseline / each evolved policy, (3) grid over (T_local, R_speed).
Outputs: fig_fitness.png, fig_boxplots.png, fig_heatmap.png, fig_best_policy.png, results.pkl
"""
import argparse, os, pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
import epidemic_ea as ea
from epidemic_ea import Params, simulate, evaluate, baseline_policy, run_ea, fitness, T_MAX
from plot_demo import make_figure

RESULTS = "results.pkl"


def _grid_task(args):
    params, T_l, r_s, seeds = args
    r = evaluate(params, ("adaptive", T_l, r_s), seeds)
    fit = np.mean(ea.W_PEAK * r["peak"] + ea.W_TOTAL * r["total"] + ea.W_DEATH * r["deaths"])
    return fit, r["cost"].mean(), r["peak"].mean(), r["total"].mean()


def compute(a):
    params = Params()
    res = dict(params=params, args=vars(a))

    # (1) independent EA runs -------------------------------------------------
    res["best"], res["hist"] = [], []
    for k in range(a.runs):
        print(f"\n=== EA run {k + 1}/{a.runs} ===", flush=True)
        best, hist = run_ea(params, pop_size=a.pop, gens=a.gens, n_seeds=a.seeds, seed=k, n_jobs=a.jobs)
        res["best"].append(best); res["hist"].append(hist)
        print("best genome:", best, flush=True)

    # (2) held-out evaluation (seeds never used in training) --------------------
    print("\n=== held-out evaluation ===", flush=True)
    test_seeds = list(range(1_000_000, 1_000_000 + a.test_seeds))
    res["eval"] = {"none": evaluate(params, ("none",), test_seeds),
                   "baseline": evaluate(params, baseline_policy(params), test_seeds)}
    for k, g in enumerate(res["best"]):
        res["eval"][f"evolved {k + 1}"] = evaluate(params, ("adaptive", g[0], g[1]), test_seeds)
    for name, r in res["eval"].items():
        print(f"{name:10s} peak {r['peak'].mean():.3f}±{r['peak'].std():.3f}  total {r['total'].mean():.3f}±"
              f"{r['total'].std():.3f}  deaths {r['deaths'].mean():.3f}  cost {r['cost'].mean():.0f}")

    # (3) grid over the genome space ---------------------------------------------
    print("\n=== grid ===", flush=True)
    Ts = np.arange(0, T_MAX + 1); rs = np.round(np.linspace(0, 1, 11), 2)
    gseeds = list(range(2_000_000, 2_000_000 + a.grid_seeds))
    tasks = [(params, int(T), float(r), gseeds) for T in Ts for r in rs]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            out = list(ex.map(_grid_task, tasks))
    else:
        out = [_grid_task(t) for t in tasks]
    out = np.array(out).reshape(len(Ts), len(rs), 4)
    res["grid"] = dict(Ts=Ts, rs=rs, fit=out[..., 0], cost=out[..., 1], peak=out[..., 2], total=out[..., 3])

    # representative run for the state/spatial figure
    res["demo"] = simulate(params, ("adaptive", *res["best"][0]), seed=1, record=True, snapshot_t=60)
    pickle.dump(res, open(RESULTS, "wb"))
    return res


# ------------------------------------------------------------------- figures
def fig_fitness(res, path):
    H = res["hist"]
    best = np.array([[h[0] for h in run] for run in H]); mean = np.array([[h[1] for h in run] for run in H])
    g = np.arange(best.shape[1])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for b in best:
        ax.plot(g, b, c="tab:blue", alpha=.25)
    ax.plot(g, best.mean(0), c="tab:blue", lw=2.5, label="Best (mean of EA runs)")
    ax.plot(g, mean.mean(0), c="tab:orange", lw=2.5, ls="--", label="Population mean (mean of EA runs)")
    ax.set_xlabel("Generation"); ax.set_ylabel("Fitness (lower = better)")
    ax.set_title(f"EA convergence ({best.shape[0]} independent runs; thin lines = single runs)")
    ax.grid(alpha=.3); ax.legend(); plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def fig_boxplots(res, path):
    names = list(res["eval"].keys())
    labels = [n.replace("evolved ", "evolved\nrun ") for n in names]
    colors = ["#bbbbbb", "#f0a860"] + ["#6a9fdb"] * (len(names) - 2)
    metrics = [("peak", "Peak infected (fraction of N)"), ("total", "Total outbreak size (fraction of N)"),
               ("deaths", "Deaths (fraction of N)"), ("cost", "Budget used (agent-steps)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
    for ax, (k, title) in zip(axes, metrics):
        bp = ax.boxplot([res["eval"][n][k] for n in names], patch_artist=True, showmeans=True)
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
        ax.set_xticks(range(1, len(names) + 1)); ax.set_xticklabels(labels, fontsize=8)
        ax.set_title(title, fontsize=10); ax.grid(alpha=.3, axis="y")
        if k == "cost":
            ax.axhline(res["params"].B, c="red", ls="--", label="Budget B"); ax.legend(fontsize=8)
    n = len(next(iter(res["eval"].values()))["peak"])
    fig.suptitle(f"Held-out evaluation, {n} unseen seeds (green triangle = mean)", y=1.0)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def fig_heatmap(res, path):
    G = res["grid"]; ext = [-0.05, 1.05, -0.5, G["Ts"].max() + 0.5]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, key, title in [(axes[0], "fit", "Fitness (lower = better)"),
                           (axes[1], "cost", "Budget used (agent-steps)")]:
        im = ax.imshow(G[key], origin="lower", aspect="auto", extent=ext, cmap="viridis_r" if key == "fit" else "magma_r")
        plt.colorbar(im, ax=ax); ax.set_title(title)
        ax.set_xlabel(r"$R_{speed}$ (speed multiplier)"); ax.set_ylabel(r"$T_{local}$ (threshold)")
        for k, g in enumerate(res["best"]):
            ax.scatter(g[1], g[0], marker="*", s=220, c="red", edgecolors="white", zorder=5,
                       label="Evolved genomes" if k == 0 else None)
        ax.legend(fontsize=8, loc="upper left")
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


def make_figures(res):
    fig_fitness(res, "fig_fitness.png"); fig_boxplots(res, "fig_boxplots.png"); fig_heatmap(res, "fig_heatmap.png")
    g = res["best"][0]
    make_figure(res["demo"], res["params"], f"evolved: T_local={g[0]}, R_speed={g[1]:.2f}", "fig_best_policy.png", 60)
    print("saved fig_fitness.png fig_boxplots.png fig_heatmap.png fig_best_policy.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3, help="independent EA runs")
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=4, help="simulations per candidate per generation")
    ap.add_argument("--test-seeds", type=int, default=50)
    ap.add_argument("--grid-seeds", type=int, default=4)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="CPU processes")
    ap.add_argument("--quick", action="store_true", help="tiny settings to test the pipeline")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.runs, a.gens, a.pop, a.seeds, a.test_seeds, a.grid_seeds = 2, 3, 6, 2, 8, 1
    res = pickle.load(open(RESULTS, "rb")) if a.plot_only else compute(a)
    make_figures(res)