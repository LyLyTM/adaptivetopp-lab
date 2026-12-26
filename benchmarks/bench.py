"""Benchmark tables for adaptivetopp-lab. Run: python3 -m benchmarks.bench"""
import random
import time
from fractions import Fraction as F

from adaptivetopp.core import (
    adaptive_target, cap_shortfall, census_weight_vectors,
    concentration_score, effective_support, equal_size_fixed_p,
    greedy_allocation, keep_for_target, normalize, oracle_size, overshoot,
    permuted, policy_masses, random_layer, run_policy, sink_layer,
    tv_distance, zipf_layer,
)


def hetero(seed=7, layers=48, n=64):
    rng = random.Random(seed)
    return [random_layer(rng, n, [0.85, 0.6, 0.3, 0.05][i % 4])
            for i in range(layers)]


def homog(c, seed=11, layers=48, n=64):
    rng = random.Random(seed)
    return [random_layer(rng, n, c) for _ in range(layers)]


def show(res):
    return ("kept %.3f mass %.4f meet %.3f waste %+.2f viol %d" % (
        float(res["mean_kept_frac"]), float(res["mean_mass"]),
        float(res["frac_meet_tau"]), float(res["mean_waste"]),
        res["cap_violations"]))


def main():
    t0 = time.time()
    layers = hetero()

    print("== 1. Heterogeneous stack (48 layers, n=64, cap=32 = 50%) ==")
    for pol in ("fixed_budget", "fixed_topp", "adaptive", "oracle"):
        print(f"  {pol:14s}", show(run_policy(layers, pol, 32)))

    print("== 2. Equal total memory: adaptive vs best fixed top-p vs greedy ==")
    ad = run_policy(layers, "adaptive", 32)
    p, eq = equal_size_fixed_p(layers, 32, ad["total_kept"])
    kept, gm, gw, gmeet = greedy_allocation(layers, ad["total_kept"], 32)
    print(f"  adaptive      total {ad['total_kept']} mass "
          f"{float(ad['mean_mass']):.4f} meet {float(ad['frac_meet_tau']):.3f}")
    print(f"  fixed p={p} total {eq['total_kept']} mass "
          f"{float(eq['mean_mass']):.4f} meet {float(eq['frac_meet_tau']):.3f}")
    print(f"  greedy        total {sum(kept)} mass {float(gm):.4f} "
          f"meet {float(gmeet):.3f} worst {float(gw):.4f}")

    print("== 3. Direction of the concentration term ==")
    for name, kw in [("diffuse-more (default)", {}),
                     ("spiky-more", dict(base=F(9, 10), conc_weight=F(-3, 10),
                                         stab_weight=F(1, 10))),
                     ("flat p=0.9", dict(base=F(9, 10), conc_weight=F(0),
                                          stab_weight=F(0)))]:
        r = run_policy(layers, "adaptive", 32, **kw)
        print(f"  {name:24s}", show(r))

    print("== 4. Homogeneous stacks: adaptivity has nothing to exploit ==")
    for c in (0.85, 0.6, 0.3, 0.05):
        L = homog(c)
        ad = run_policy(L, "adaptive", 32)
        p, eq = equal_size_fixed_p(L, 32, ad["total_kept"])
        print(f"  c={c}: adaptive kept {float(ad['mean_kept_frac']):.3f} "
              f"mass {float(ad['mean_mass']):.4f} | equal-size fixed "
              f"p={p} mass {float(eq['mean_mass']):.4f}")

    print("== 5. Cap sweep (heterogeneous): unallocated memory ==")
    for cap in (8, 16, 24, 32, 48):
        ad = run_policy(layers, "adaptive", cap)
        fb = run_policy(layers, "fixed_budget", cap)
        unalloc = F(cap, 64) - ad["mean_kept_frac"]
        print(f"  cap {cap:2d}: adaptive kept "
              f"{float(ad['mean_kept_frac']):.3f} mass "
              f"{float(ad['mean_mass']):.4f} meet "
              f"{float(ad['frac_meet_tau']):.3f} unalloc "
              f"{float(unalloc):.3f} | fixed-budget mass "
              f"{float(fb['mean_mass']):.4f} meet "
              f"{float(fb['frac_meet_tau']):.3f}")

    print("== 6. Stability signal on permuted identical profiles ==")
    base = zipf_layer(32, 2)
    rng = random.Random(3)
    L = [base] + [permuted(base, rng.sample(range(32), 32))
                  for _ in range(15)]
    tv = sum(tv_distance(L[i], L[i - 1]) for i in range(1, 16)) / 15
    print(f"  mean adjacent TV {float(tv):.4f} (sorted profiles identical)")
    for sw in (F(0), F(1, 10), F(3, 10)):
        r = run_policy(L, "adaptive", 16, stab_weight=sw)
        print(f"  stab_weight {sw}: kept {float(r['mean_kept_frac']):.3f} "
              f"mass {float(r['mean_mass']):.4f}")

    print("== 7. Attention sink distorts the concentration signal ==")
    for sm in (F(0), F(1, 4), F(1, 2), F(3, 4)):
        p = zipf_layer(64, 1) if sm == 0 else sink_layer(64, sm, 1)
        k, mass = keep_for_target(p, adaptive_target(p, None), cap=32)
        print(f"  sink {sm}: conc {float(concentration_score(p)):.3f} "
              f"eff {float(effective_support(p)):.1f} target "
              f"{float(adaptive_target(p, None)):.3f} oracle90 "
              f"{oracle_size(p, F(9, 10))} kept {k} mass {float(mass):.4f}")

    print("== 8. Census n=6 weights<=4: cap binding and overshoot ==")
    cnt = bind = 0
    overs = []
    for combo in census_weight_vectors(6, 4):
        p = normalize(combo)
        t = adaptive_target(p, None)
        cnt += 1
        bind += 1 if cap_shortfall(p, t, 3) > 0 else 0
        overs.append(overshoot(p, t)[0])
    print(f"  {cnt} profiles, cap=3 binds {bind}, mean overshoot "
          f"{float(sum(overs) / cnt):.4f}, max {float(max(overs)):.4f}")

    print("== 9. Worst layer under each policy (heterogeneous) ==")
    for pol in ("fixed_budget", "fixed_topp", "adaptive"):
        masses = policy_masses(layers, pol, 32)
        print(f"  {pol:14s} worst {float(min(masses)):.4f} "
              f"mean {float(sum(masses) / len(masses)):.4f}")

    print("== 10. Prompt-to-prompt variance of retained size ==")
    for name, mk in [("heterogeneous", lambda s: hetero(seed=s)),
                     ("homogeneous c=0.6", lambda s: homog(0.6, seed=s))]:
        totals = [run_policy(mk(s), "adaptive", 32)["total_kept"]
                  for s in range(20)]
        print(f"  {name}: total kept min {min(totals)} max {max(totals)} "
              f"mean {sum(totals) / len(totals):.1f} (cap total 1536)")

    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
