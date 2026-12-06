"""
Follow-up experiments that check HOW the evolved policy wins.

  A) Baseline strength : is the gain from targeting, or only from stronger slowing?
  B) Budget sensitivity: B = 6000 / 12000 / 18000 / 36000
  C) Observation       : agents see all infectious neighbours vs symptomatic only
  + bootstrap 95% CI of the difference to the baseline

Usage:
  python extra_experiments.py --jobs 8                 # uses best genome from results.pkl
  python extra_experiments.py --genome 0 0.03 --jobs 8
  python extra_experiments.py --quick                  # tiny test
Outputs: fig_baseline_strength.png, fig_budget.png, fig_observation.png, extra_results.pkl
"""
import argparse, os, pickle
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from epidemic_ea import Params, evaluate, baseline_policy

SEEDS0 = 3_000_000          # held-out seeds, different from EA, test and grid seeds


def _task(a):
    params, policy, seeds = a
    return evaluate(params, policy, seeds)


def run_all(conds, jobs):
    """conds: dict name -> (params, policy, seeds)"""
    names = list(conds)
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            out = list(ex.map(_task, [conds[n] for n in names]))
    else:
        out = [_task(conds[n]) for n in names]
    return dict(zip(names, out))


def boot_diff(a, b, n=5000, seed=0):
    """Paired percentile-bootstrap CI for mean(a - b), aligned by simulation seed.

    See Efron (1979) and the SciPy bootstrap documentation on paired resampling.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap requires samples with matching shapes")
    rng = np.random.default_rng(seed)
    differences = a - b
    indices = rng.integers(0, len(differences), size=(n, len(differences)))
    bootstrap_means = differences[indices].mean(axis=1)
    return np.percentile(bootstrap_means, [2.5, 97.5])


def fmt(r):
    return (f"peak {r['peak'].mean():.3f}±{r['peak'].std():.3f}  total {r['total'].mean():.3f}±"
            f"{r['total'].std():.3f}  deaths {r['deaths'].mean():.3f}  cost {r['cost'].mean():.0f}")


def main(a):
    params = Params()
    if a.genome:
        g = [int(a.genome[0]), float(a.genome[1])]
    else:
        res = pickle.load(open("results.pkl", "rb"))
        g = res["best"][0]
    print("evolved genome used:", g)
    seeds = list(range(SEEDS0, SEEDS0 + a.n_seeds))
    adaptive = ("adaptive", g[0], g[1])
    out = {}

    # ---- A) baseline strength ---------------------------------------------------
    A = {"none": (params, ("none",), seeds),
         "random, speed 0.3 (original baseline)": (params, baseline_policy(params, 0.3), seeds),
         "random, speed 0.1": (params, baseline_policy(params, 0.1), seeds),
         "random, speed 0.0": (params, baseline_policy(params, 0.0), seeds),
         f"targeted, T_local={g[0]}, speed 0.3": (params, ("adaptive", g[0], 0.3), seeds),
         f"evolved (T_local={g[0]}, speed {g[1]:.2f})": (params, adaptive, seeds)}
    out["A"] = run_all(A, a.jobs)
    print("\n== A) baseline strength ==")
    for k, r in out["A"].items():
        print(f"{k:42s}", fmt(r))
    ref = out["A"]["random, speed 0.0"]; ev = out["A"][f"evolved (T_local={g[0]}, speed {g[1]:.2f})"]
    for m in ("peak", "total", "deaths"):
        lo, hi = boot_diff(ev[m], ref[m])
        print(f"  evolved - random(0.0), {m}: {ev[m].mean() - ref[m].mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")

    # ---- B) budget sensitivity ---------------------------------------------------
    Bs = [6000, 12000, 18000, 36000] if not a.quick else [6000, 18000]
    B = {}
    for b in Bs:
        p = replace(params, B=b)
        B[(b, "baseline 0.3")] = (p, baseline_policy(p, 0.3), seeds)
        B[(b, "random 0.0")] = (p, baseline_policy(p, 0.0), seeds)
        B[(b, "evolved")] = (p, adaptive, seeds)
    out["B"] = run_all(B, a.jobs)
    print("\n== B) budget sensitivity (genome kept fixed, not re-evolved) ==")
    for k, r in out["B"].items():
        print(f"B={k[0]:6d} {k[1]:13s}", fmt(r))

    # ---- C) what agents can observe ---------------------------------------------
    pS = replace(params, obs_symptomatic_only=True)
    C = {"all infectious": (params, adaptive, seeds),
         "symptomatic only": (pS, adaptive, seeds),
         "random 0.0 (reference)": (params, baseline_policy(params, 0.0), seeds),
         "none (reference)": (params, ("none",), seeds)}
    out["C"] = run_all(C, a.jobs)
    print("\n== C) observation ==")
    for k, r in out["C"].items():
        print(f"{k:24s}", fmt(r))

    pickle.dump(dict(out=out, genome=g, Bs=Bs), open("extra_results.pkl", "wb"))
    make_figs(out, Bs, g)


def make_figs(out, Bs, g):
    # A: boxplots
    A = out["A"]; names = list(A)
    cols = ["#bbbbbb", "#f0a860", "#f0a860", "#f0a860", "#9fc8a0", "#6a9fdb"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (k, t) in zip(axes, [("peak", "Peak infected"), ("total", "Total outbreak size"), ("deaths", "Deaths")]):
        bp = ax.boxplot([A[n][k] for n in names], patch_artist=True, showmeans=True)
        for patch, c in zip(bp["boxes"], cols):
            patch.set_facecolor(c)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels([n.replace(", ", "\n").replace(" (", "\n(") for n in names], fontsize=6.5)
        ax.set_title(t + " (fraction of N)"); ax.grid(alpha=.3, axis="y")
    fig.suptitle("Is the gain from targeting or from stronger slowing? (same budget B)")
    plt.tight_layout(); plt.savefig("fig_baseline_strength.png", dpi=150); plt.close()

    # B: lines over budget
    B = out["B"]; fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (k, t) in zip(axes, [("peak", "Peak infected"), ("total", "Total outbreak size"), ("deaths", "Deaths")]):
        for pol, c in [("baseline 0.3", "#f0a860"), ("random 0.0", "#c06020"), ("evolved", "#3070c0")]:
            m = np.array([B[(b, pol)][k].mean() for b in Bs]); s = np.array([B[(b, pol)][k].std() for b in Bs])
            ax.errorbar(Bs, m, yerr=s, marker="o", capsize=3, c=c, label=pol)
        ax.set_xlabel("Budget B (agent-steps)"); ax.set_title(t); ax.grid(alpha=.3)
    axes[0].legend(fontsize=8); plt.tight_layout(); plt.savefig("fig_budget.png", dpi=150); plt.close()

    # C: bars
    C = out["C"]; names = list(C); fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (k, t) in zip(axes, [("peak", "Peak infected"), ("total", "Total outbreak size"), ("deaths", "Deaths")]):
        ax.bar(range(len(names)), [C[n][k].mean() for n in names], yerr=[C[n][k].std() for n in names],
               capsize=4, color=["#6a9fdb", "#9fb8e0", "#f0a860", "#bbbbbb"])
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7, rotation=15)
        ax.set_title(t); ax.grid(alpha=.3, axis="y")
    plt.tight_layout(); plt.savefig("fig_observation.png", dpi=150); plt.close()
    print("\nsaved fig_baseline_strength.png fig_budget.png fig_observation.png extra_results.pkl")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--genome", nargs=2, help="T_local R_speed (default: best genome of EA run 1)")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.n_seeds = 3
    main(a)