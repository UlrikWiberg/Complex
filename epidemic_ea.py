"""
Spatial agent-based epidemic model + Evolutionary Algorithm for adaptive,
locally triggered mobility interventions under a fixed budget B.

Disease states: S, A (asymptomatic), SY (symptomatic), C (critical), D (dead),
R (recovered).  "Quarantined" is not a disease state: it is a flag marking
agents whose speed is reduced (restricted) in the current step.

Budget B = cumulative number of restricted agent-time steps (each step an
agent spends restricted costs 1). Hard cap: once spent, nobody can be restricted.
Structure follows the PyCX pattern (initialize / update / observe) but uses
numpy arrays so that thousands of simulations are fast enough for the EA.
"""
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor
import numpy as np

S, A, SY, C, D, R = range(6)
NAMES = ["Susceptible", "Asymptomatic", "Symptomatic", "Critical", "Dead", "Recovered"]


# ----------------------------------------------------------------- parameters
@dataclass(frozen=True)
class Params:
    N: int = 200             # number of agents
    L: float = 60.0          # side of square world
    v0: float = 2.0          # normal step length
    Rc: float = 3.0          # transmission radius
    R_obs: float = 6.0       # local observation radius (policy)
    p_inf: float = 0.15      # infection prob. per symptomatic agent within Rc per step
    rel_A: float = 0.5       # asymptomatic agents are this much as infectious
    sigma: float = 0.02      # A  -> SY  per step
    gamma_A: float = 0.02    # A  -> R   per step
    kappa: float = 0.01      # SY -> C   per step
    gamma_S: float = 0.04    # SY -> R   per step
    mu: float = 0.05         # C  -> D   per step
    gamma_C: float = 0.05    # C  -> R   per step
    I0: int = 5              # initially infected (asymptomatic)
    T: int = 300             # simulation length (steps)
    B: int = 18000           # budget = 30% of N*T (restricted agent-steps)
    obs_symptomatic_only: bool = False  # True: agents only "see" symptomatic neighbours


# ------------------------------------------------------------------ simulation
def simulate(params, policy, seed, record=False, snapshot_t=None):
    """
    policy = ("none",)
           | ("adaptive", T_local, R_speed)
           | ("random", R_speed, fraction)   # non-targeted baseline
    Critical and dead agents do not move or transmit (hospitalised / dead).
    Returns dict: peak (max fraction currently infected = A+SY+C), total (fraction
    ever infected), deaths (fraction), cost (restricted agent-steps).
    """
    p = params
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, p.L, size=(p.N, 2))
    state = np.zeros(p.N, dtype=int)
    state[rng.choice(p.N, p.I0, replace=False)] = A

    budget_left, cost = p.B, 0
    peak = int(np.count_nonzero((state == A) | (state == SY) | (state == C)))
    counts, quarantined, cost_curve, snap = [], [], [], None

    for t in range(p.T):
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)
        asym, sym = state == A, state == SY
        infectious = asym | sym
        mobile = (state != C) & (state != D)
        speed = np.where(mobile, p.v0, 0.0)
        restricted = np.zeros(p.N, dtype=bool)

        # ---------- policy: decide which agents are restricted this step
        if policy[0] == "adaptive" and budget_left > 0:
            _, T_local, r_speed = policy
            seen = sym if p.obs_symptomatic_only else infectious
            # The distance matrix includes each agent's zero-distance self-pair; exclude it when infectious.
            n_obs = ((d2 < p.R_obs ** 2) & seen[None, :]).sum(axis=1) - seen.astype(int)
            cand = np.where(mobile & (n_obs > T_local))[0]
            if len(cand) > budget_left:                          # hard budget cap:
                order = np.argsort(-n_obs[cand], kind="stable")  # highest risk first; ties keep agent-index order
                cand = cand[order[:budget_left]]
            restricted[cand] = True
            speed[cand] = r_speed * p.v0
        elif policy[0] == "random" and budget_left > 0:
            _, r_speed, frac = policy
            pool = np.where(mobile)[0]
            k = min(int(round(frac * p.N)), budget_left, len(pool))
            cand = rng.choice(pool, k, replace=False)            # ignores infection status
            restricted[cand] = True
            speed[cand] = r_speed * p.v0
        n_restr = int(restricted.sum())
        budget_left -= n_restr
        cost += n_restr

        # ---------- movement: random walk, reflecting boundaries
        ang = rng.uniform(0, 2 * np.pi, p.N)
        pos += speed[:, None] * np.c_[np.cos(ang), np.sin(ang)]
        pos = np.where(pos < 0, -pos, pos)
        pos = np.where(pos > p.L, 2 * p.L - pos, pos)

        # ---------- transmission: use start-of-step contacts; movement affects contacts next step
        near = d2 < p.Rc ** 2
        kA = (near & asym[None, :]).sum(axis=1)
        kS = (near & sym[None, :]).sum(axis=1)
        # Model assumption: each nearby infectious agent is an independent transmission attempt.
        # p_catch is therefore the chance of at least one successful attempt.
        p_catch = 1 - (1 - p.p_inf) ** kS * (1 - p.p_inf * p.rel_A) ** kA
        new_inf = (state == S) & (rng.random(p.N) < p_catch)

        # ---------- disease progression
        # Model assumption: disjoint intervals of one uniform draw encode mutually exclusive per-step transitions;
        # the unused probability remains in the current state.
        u = rng.random(p.N)
        new = state.copy()
        m = state == A
        new[m & (u < p.sigma)] = SY
        new[m & (u >= p.sigma) & (u < p.sigma + p.gamma_A)] = R
        m = state == SY
        new[m & (u < p.kappa)] = C
        new[m & (u >= p.kappa) & (u < p.kappa + p.gamma_S)] = R
        m = state == C
        new[m & (u < p.mu)] = D
        new[m & (u >= p.mu) & (u < p.mu + p.gamma_C)] = R
        new[new_inf] = A
        state = new

        c = np.bincount(state, minlength=6)
        peak = max(peak, int(c[A] + c[SY] + c[C]))
        if record:
            counts.append(c)
            quarantined.append(n_restr)
            cost_curve.append(cost)
            if t == snapshot_t:
                snap = (pos.copy(), state.copy(), restricted.copy())

    c = np.bincount(state, minlength=6)
    out = dict(peak=peak / p.N, total=(p.N - c[S]) / p.N, deaths=c[D] / p.N, cost=cost)
    if record:
        out.update(counts=np.array(counts), quarantined=np.array(quarantined),
                   cost_curve=np.array(cost_curve), snapshot=snap)
    return out


def evaluate(params, policy, seeds):
    """Run a policy on a list of seeds, return arrays of the outcome metrics."""
    res = [simulate(params, policy, s) for s in seeds]
    return {k: np.array([r[k] for r in res]) for k in ("peak", "total", "deaths", "cost")}


# ------------------------------------------------------------------- baseline
def baseline_policy(params, r_speed=0.3):
    """Non-targeted: each step a random fraction of agents is slowed. The
    fraction spreads budget B evenly over the whole run: B / (N*T). Parameters
    are fixed, not optimised."""
    return ("random", r_speed, params.B / (params.N * params.T))


# ------------------------------------------------------------------------ EA
T_MAX = 10                       # T_local in {0..T_MAX}
W_PEAK, W_TOTAL, W_DEATH = 0.5, 0.5, 0.0   # fitness weights (set W_DEATH > 0 to penalise deaths)


def fitness(params, genome, seeds):
    """Lower is better. Budget is respected by construction (hard cap)."""
    T_local, r_speed = genome
    r = evaluate(params, ("adaptive", int(T_local), float(r_speed)), seeds)
    return float(np.mean(W_PEAK * r["peak"] + W_TOTAL * r["total"] + W_DEATH * r["deaths"]))


def _fit_task(args):                         # top-level so it can be pickled for multiprocessing
    return fitness(*args)


def random_genome(rng):
    return [int(rng.integers(0, T_MAX + 1)), float(rng.uniform(0, 1))]


def tournament(pop, fit, rng, k=3):
    idx = rng.choice(len(pop), k, replace=False)
    return pop[idx[np.argmin(fit[idx])]]


def crossover(a, b, rng, alpha=0.3):
    """BLX-alpha blend crossover (Eshelman & Schaffer, 1993); T_local is rounded afterwards."""
    child = []
    for x, y in zip(a, b):
        lo, hi = min(x, y), max(x, y)
        w = hi - lo
        child.append(rng.uniform(lo - alpha * w, hi + alpha * w))
    return child


def repair(g):
    return [int(np.clip(round(g[0]), 0, T_MAX)), float(np.clip(g[1], 0.0, 1.0))]


def mutate(g, rng, p_mut=0.3):
    g = list(g)
    if rng.random() < p_mut:
        g[0] += rng.normal(0, 1.5)
    if rng.random() < p_mut:
        g[1] += rng.normal(0, 0.15)
    return repair(g)


def run_ea(params, pop_size=20, gens=25, n_seeds=5, elite=2, seed=0, verbose=True, n_jobs=1):
    """
    Common random numbers: all candidates in a generation use the same seeds.
    New seeds each generation -> less overfitting to a fixed set of runs.
    Elites are re-evaluated every generation so fitness values stay comparable.
    Returns (best genome of the final generation, history of (best, mean, genome)).
    """
    rng = np.random.default_rng(seed)
    pop = [random_genome(rng) for _ in range(pop_size)]
    history = []
    ex = ProcessPoolExecutor(n_jobs) if n_jobs > 1 else None
    try:
        for gen in range(gens):
            seeds = [10_000 * (seed + 1) + 100 * gen + i for i in range(n_seeds)]
            tasks = [(params, g, seeds) for g in pop]
            fit = np.array(list(ex.map(_fit_task, tasks)) if ex else [_fit_task(t) for t in tasks])
            i_best = int(np.argmin(fit))
            history.append((float(fit[i_best]), float(fit.mean()), list(pop[i_best])))
            if verbose:
                print(f"gen {gen:2d}  best={fit[i_best]:.4f}  mean={fit.mean():.4f}  genome={pop[i_best]}", flush=True)
            if gen == gens - 1:
                break
            order = np.argsort(fit)
            new_pop = [list(pop[i]) for i in order[:elite]]       # elitism
            pa = np.array(pop, dtype=object)
            while len(new_pop) < pop_size:
                a, b = tournament(pa, fit, rng), tournament(pa, fit, rng)
                new_pop.append(mutate(repair(crossover(a, b, rng)), rng))
            pop = new_pop
    finally:
        if ex:
            ex.shutdown()
    return list(history[-1][2]), history