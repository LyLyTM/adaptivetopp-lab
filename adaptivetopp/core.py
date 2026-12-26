"""Adaptive Top-p KV cache eviction, exact rational toy formalisation.

Inspired by the abstract of arXiv:2612.38937 (Baron et al., "Beyond Fixed
Budgets: Efficient KV Cache Eviction via Adaptive Top-p (ATP)").  Only the
abstract was read, so the concentration/stability statistics and the
target mapping below are this lab's own definitions, not the paper's.
All arithmetic is exact (fractions.Fraction); randomness is seeded.

Model
-----
A layer's prefill attention is a probability vector over n tokens
(Fraction entries summing to 1).  A retention policy keeps a set of
tokens; quality is the retained attention mass, cost is the number of
tokens kept.  Policies compared:

* fixed budget   -- keep the top-B tokens of every layer (B = cap).
* fixed top-p    -- keep the smallest top-mass prefix reaching p,
                    truncated at the hard cap.
* adaptive (ATP toy) -- per-layer target p_l derived from two prefill
                    statistics: concentration (Herfindahl index of the
                    layer) and adjacent-layer instability (total
                    variation distance to the previous layer).  Keep the
                    smallest prefix reaching p_l, truncated at the cap.
* oracle         -- smallest prefix reaching a quality threshold tau
                    (no cap): the per-layer lower bound on size.

Retained size is therefore an output of the prompt under ATP, while the
cap is a provisioning ceiling that is never exceeded.
"""
from fractions import Fraction
from itertools import combinations_with_replacement
import random

F = Fraction


# ---------------------------------------------------------------- basics
def normalize(weights):
    """Integer/rational weights -> probability vector of Fractions."""
    ws = [F(w) for w in weights]
    total = sum(ws)
    if total <= 0:
        raise ValueError("weights must have positive sum")
    return tuple(w / total for w in ws)


def sorted_desc(p):
    return tuple(sorted(p, reverse=True))


def prefix_masses(p):
    """Cumulative mass of the top-k tokens, k = 0..n (exact)."""
    out = [F(0)]
    for w in sorted_desc(p):
        out.append(out[-1] + w)
    return out


def topk_mass(p, k):
    return prefix_masses(p)[k]


def herfindahl(p):
    """Concentration: sum p_i^2 in [1/n, 1]."""
    return sum((w * w for w in p), F(0))


def effective_support(p):
    """1 / Herfindahl: effective number of tokens carrying the mass."""
    return F(1) / herfindahl(p)


def tv_distance(p, q):
    """Total variation distance between two layers (token-aligned)."""
    if len(p) != len(q):
        raise ValueError("layers must share token count")
    return sum((abs(a - b) for a, b in zip(p, q)), F(0)) / 2


def overlap_topk(p, q, k):
    """|top-k(p) intersect top-k(q)| / k, ties broken by token index."""
    def topk(v):
        order = sorted(range(len(v)), key=lambda i: (-v[i], i))
        return set(order[:k])
    return F(len(topk(p) & topk(q)), k)


# -------------------------------------------------------------- retention
def keep_for_target(p, target, cap=None):
    """Smallest top-mass prefix reaching `target`, truncated at `cap`.

    Returns (kept_count, retained_mass).  The cap is hard: kept_count
    never exceeds it, even if the target is then missed.
    """
    masses = prefix_masses(p)
    n = len(p)
    limit = n if cap is None else min(cap, n)
    k = 0
    while k < limit and masses[k] < target:
        k += 1
    return k, masses[k]


def keep_fixed_budget(p, budget):
    masses = prefix_masses(p)
    k = min(budget, len(p))
    return k, masses[k]


def oracle_size(p, tau):
    """Smallest prefix reaching mass tau (uncapped lower bound)."""
    return keep_for_target(p, tau, cap=None)[0]


# ------------------------------------------------------------ ATP mapping
def concentration_score(p):
    """Concentration in [0,1): 1 - effective_support/n.

    0 for uniform attention, approaching 1 as mass collapses onto few
    tokens.  (The Herfindahl index normalised by its range compresses
    realistic profiles into [0, 0.1] at n=64; effective support spreads
    them over the full interval.)
    """
    return 1 - effective_support(p) / len(p)


def adaptive_target(p, prev, base=F(3, 5), conc_weight=F(3, 10),
                    stab_weight=F(1, 10)):
    """Lab-defined ATP target.

    p_l = base + conc_weight * (1 - concentration)
               + stab_weight * instability,
    clamped to [0, 1].  With conc_weight > 0 diffuse layers must
    retain more mass; conc_weight < 0 reverses the direction (spend
    where mass is cheap).  `prev=None` (first layer) counts as
    instability 0.
    """
    instab = F(0) if prev is None else tv_distance(p, prev)
    t = base + conc_weight * (1 - concentration_score(p)) \
        + stab_weight * instab
    return max(F(0), min(F(1), t))


# ---------------------------------------------------------------- policies
def run_policy(layers, policy, cap, tau=F(9, 10), p_fixed=F(9, 10),
               **atp_kw):
    """Run one policy over a stack of layers.

    Returns dict of exact aggregates: mean kept fraction, mean retained
    mass, fraction of layers meeting tau, mean waste vs oracle(tau)
    (kept - oracle, can be negative when tau is missed), cap violations.
    """
    n = len(layers[0])
    kept_total = 0
    mass_total = F(0)
    met = 0
    waste_total = 0
    violations = 0
    prev = None
    for p in layers:
        if policy == "fixed_budget":
            k, mass = keep_fixed_budget(p, cap)
        elif policy == "fixed_topp":
            k, mass = keep_for_target(p, p_fixed, cap=cap)
        elif policy == "adaptive":
            target = adaptive_target(p, prev, **atp_kw)
            k, mass = keep_for_target(p, target, cap=cap)
        elif policy == "oracle":
            k, mass = keep_for_target(p, tau, cap=None)
        else:
            raise ValueError(policy)
        if k > cap and policy != "oracle":
            violations += 1
        kept_total += k
        mass_total += mass
        met += 1 if mass >= tau else 0
        waste_total += k - oracle_size(p, tau)
        prev = p
    L = len(layers)
    return {
        "mean_kept_frac": F(kept_total, L * n),
        "mean_mass": mass_total / L,
        "frac_meet_tau": F(met, L),
        "mean_waste": F(waste_total, L),
        "cap_violations": violations,
        "total_kept": kept_total,
    }


# ------------------------------------------------------- attention families
def zipf_layer(n, s):
    """Weights 1/(i+1)^s for integer s (exact)."""
    return normalize([F(1, (i + 1) ** s) for i in range(n)])


def sink_layer(n, sink_mass, s=1):
    """First token (attention sink) takes sink_mass; rest Zipf(s)."""
    rest = zipf_layer(n - 1, s)
    return (F(sink_mass),) + tuple((1 - sink_mass) * w for w in rest)


def two_block_layer(n, block, block_mass):
    """`block` hot tokens share block_mass, the rest share the remainder."""
    hot = F(block_mass) / block
    cold = (1 - block_mass) / (n - block)
    return tuple([hot] * block + [cold] * (n - block))


def permuted(p, perm):
    return tuple(p[perm[i]] for i in range(len(p)))


def random_layer(rng, n, concentration):
    """Seeded integer-weight layer; larger concentration = spikier.

    Weights are 1 + geometric-ish draws: w_i = 1 + floor(exp draw)
    approximated by repeated coin flips, scaled by `concentration`.
    """
    weights = []
    for _ in range(n):
        w = 1
        while rng.random() < concentration:
            w *= 2
            if w > 2 ** 20:
                break
        weights.append(w)
    rng.shuffle(weights)
    return normalize(weights)


def census_weight_vectors(n, max_w):
    """All multisets of n weights in [1, max_w] (sorted, canonical).

    Each yields one attention profile up to token permutation.
    """
    for combo in combinations_with_replacement(range(1, max_w + 1), n):
        yield combo


# ------------------------------------------------------------- diagnostics
def overshoot(p, target):
    """Mass kept beyond target because tokens are discrete.

    Returns (overshoot, last_token_mass): retained - target and the
    mass of the marginal token.  Overshoot < last token always.
    """
    masses = prefix_masses(p)
    k = 0
    while k < len(p) and masses[k] < target:
        k += 1
    if k == 0:
        return F(0), F(0)
    return masses[k] - target, sorted_desc(p)[k - 1]


def cap_shortfall(p, target, cap):
    """Mass missed because the hard cap binds before target is reached."""
    k, mass = keep_for_target(p, target, cap=cap)
    return max(F(0), target - mass)


def equal_size_fixed_p(layers, cap, target_total_kept):
    """Best fixed top-p (grid search) whose total kept <= target.

    Used for equal-average-size comparisons: adaptivity must win at the
    same memory, not merely by keeping less.  Grid over p in 1/200
    steps; returns (p, result dict) maximising mean mass subject to
    total_kept <= target_total_kept, or None.
    """
    best = None
    for num in range(0, 201):
        p = F(num, 200)
        res = run_policy(layers, "fixed_topp", cap, p_fixed=p)
        if res["total_kept"] <= target_total_kept:
            if best is None or res["mean_mass"] > best[1]["mean_mass"]:
                best = (p, res)
    return best


def greedy_allocation(layers, total_budget, cap):
    """Allocate a total token budget by largest marginal mass first.

    This is the exact optimum for mean retained mass under a total
    budget and per-layer cap (matroid/greedy on nested prefixes: each
    layer's marginal masses are nonincreasing).  Returns (kept list,
    mean mass, worst-layer mass, fraction meeting tau=9/10).
    Ties broken by layer index; comparisons on exact Fractions via
    sorting all marginal tokens.
    """
    marginals = []
    for i, p in enumerate(layers):
        for j, w in enumerate(sorted_desc(p)[:cap]):
            marginals.append((w, -i, -j, i))
    marginals.sort(reverse=True)
    kept = [0] * len(layers)
    for w, _ni, _nj, i in marginals[:total_budget]:
        kept[i] += 1
    masses = [prefix_masses(layers[i])[kept[i]] for i in range(len(layers))]
    L = len(layers)
    return kept, sum(masses, F(0)) / L, min(masses), \
        F(sum(1 for m in masses if m >= F(9, 10)), L)


def policy_masses(layers, policy, cap, **kw):
    """Per-layer retained masses under a policy (exact list)."""
    masses = []
    prev = None
    for p in layers:
        if policy == "fixed_budget":
            k, mass = keep_fixed_budget(p, cap)
        elif policy == "fixed_topp":
            k, mass = keep_for_target(p, kw.get("p_fixed", F(9, 10)), cap=cap)
        elif policy == "adaptive":
            target = adaptive_target(p, prev, **kw)
            k, mass = keep_for_target(p, target, cap=cap)
        else:
            raise ValueError(policy)
        masses.append(mass)
        prev = p
    return masses
