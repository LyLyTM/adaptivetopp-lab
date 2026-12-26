import random
import unittest
from fractions import Fraction as F

from adaptivetopp.core import (
    adaptive_target, cap_shortfall, census_weight_vectors,
    concentration_score, effective_support, equal_size_fixed_p,
    greedy_allocation, herfindahl, keep_fixed_budget, keep_for_target,
    normalize, oracle_size, overlap_topk, overshoot, permuted,
    policy_masses, prefix_masses, random_layer, run_policy, sink_layer,
    sorted_desc, topk_mass, tv_distance, two_block_layer, zipf_layer,
)


def hetero_stack(seed=7, layers=48, n=64):
    rng = random.Random(seed)
    return [random_layer(rng, n, [0.85, 0.6, 0.3, 0.05][i % 4])
            for i in range(layers)]


class TestBasics(unittest.TestCase):
    def test_normalize_exact(self):
        p = normalize([1, 1, 2])
        self.assertEqual(p, (F(1, 4), F(1, 4), F(1, 2)))
        self.assertEqual(sum(p), 1)

    def test_prefix_masses(self):
        p = normalize([3, 1, 2])
        self.assertEqual(prefix_masses(p), [F(0), F(1, 2), F(5, 6), F(1)])
        self.assertEqual(topk_mass(p, 2), F(5, 6))

    def test_herfindahl_bounds(self):
        self.assertEqual(herfindahl(normalize([1] * 8)), F(1, 8))
        self.assertEqual(herfindahl((F(1), F(0), F(0))), F(1))
        self.assertEqual(effective_support(normalize([1] * 8)), F(8))

    def test_concentration_uniform_zero(self):
        self.assertEqual(concentration_score(normalize([1] * 64)), F(0))
        self.assertGreater(concentration_score(zipf_layer(64, 2)),
                           concentration_score(zipf_layer(64, 1)))

    def test_tv_distance(self):
        p = normalize([3, 1])
        q = normalize([1, 3])
        self.assertEqual(tv_distance(p, q), F(1, 2))
        self.assertEqual(tv_distance(p, p), F(0))
        # permutation of same profile: TV large, sorted profile identical
        base = zipf_layer(16, 2)
        rev = permuted(base, list(reversed(range(16))))
        self.assertEqual(sorted_desc(base), sorted_desc(rev))
        self.assertGreater(tv_distance(base, rev), F(1, 2))

    def test_overlap_topk(self):
        p = normalize([8, 4, 2, 1])
        q = normalize([1, 2, 4, 8])
        self.assertEqual(overlap_topk(p, q, 2), F(0))
        self.assertEqual(overlap_topk(p, p, 2), F(1))


class TestRetention(unittest.TestCase):
    def test_keep_for_target_minimal(self):
        p = zipf_layer(32, 1)
        k, mass = keep_for_target(p, F(9, 10))
        self.assertGreaterEqual(mass, F(9, 10))
        self.assertLess(prefix_masses(p)[k - 1], F(9, 10))
        self.assertEqual(k, oracle_size(p, F(9, 10)))

    def test_cap_is_hard(self):
        p = normalize([1] * 64)
        k, mass = keep_for_target(p, F(99, 100), cap=32)
        self.assertEqual(k, 32)
        self.assertEqual(mass, F(1, 2))
        self.assertEqual(cap_shortfall(p, F(99, 100), 32), F(49, 100))

    def test_overshoot_below_last_token(self):
        rng = random.Random(1)
        for _ in range(50):
            p = random_layer(rng, 24, 0.5)
            over, last = overshoot(p, F(4, 5))
            self.assertGreaterEqual(over, F(0))
            self.assertLess(over, last) if last else None

    def test_fixed_budget(self):
        p = two_block_layer(10, 2, F(4, 5))
        k, mass = keep_fixed_budget(p, 2)
        self.assertEqual((k, mass), (2, F(4, 5)))


class TestAdaptive(unittest.TestCase):
    def test_target_direction(self):
        diffuse = normalize([1] * 64)
        spiky = zipf_layer(64, 2)
        # default: diffuse layers get the higher target
        self.assertGreater(adaptive_target(diffuse, None),
                           adaptive_target(spiky, None))
        # reversed weight flips the ordering
        kw = dict(base=F(9, 10), conc_weight=F(-3, 10), stab_weight=F(0))
        self.assertLess(adaptive_target(diffuse, None, **kw),
                        adaptive_target(spiky, None, **kw))

    def test_instability_raises_target(self):
        p = zipf_layer(32, 2)
        rev = permuted(p, list(reversed(range(32))))
        self.assertGreater(adaptive_target(p, rev),
                           adaptive_target(p, p))

    def test_target_clamped(self):
        p = normalize([1] * 4)
        t = adaptive_target(p, None, base=F(9, 10), conc_weight=F(9, 10),
                            stab_weight=F(0))
        self.assertEqual(t, F(1))

    def test_cap_never_violated_census(self):
        count = 0
        for combo in census_weight_vectors(6, 4):
            p = normalize(combo)
            k, _ = keep_for_target(p, adaptive_target(p, None), cap=3)
            self.assertLessEqual(k, 3)
            count += 1
        self.assertEqual(count, 84)  # C(6+4-1, 6)

    def test_sink_inflates_concentration(self):
        plain = zipf_layer(64, 1)
        sink = sink_layer(64, F(1, 2), 1)
        self.assertGreater(concentration_score(sink),
                           concentration_score(plain))
        self.assertLess(oracle_size(sink, F(9, 10)),
                        oracle_size(plain, F(9, 10)))


class TestPolicies(unittest.TestCase):
    def test_run_policy_no_violations(self):
        layers = hetero_stack()
        for pol in ("fixed_budget", "fixed_topp", "adaptive"):
            res = run_policy(layers, pol, 32)
            self.assertEqual(res["cap_violations"], 0)

    def test_oracle_meets_tau(self):
        layers = hetero_stack()
        res = run_policy(layers, "oracle", 32)
        self.assertEqual(res["frac_meet_tau"], F(1))
        self.assertEqual(res["mean_waste"], F(0))

    def test_adaptive_leaves_memory_unallocated(self):
        layers = hetero_stack()
        ad = run_policy(layers, "adaptive", 32)
        fb = run_policy(layers, "fixed_budget", 32)
        self.assertLess(ad["mean_kept_frac"], fb["mean_kept_frac"])

    def test_greedy_optimal_mean_mass(self):
        layers = hetero_stack()
        ad = run_policy(layers, "adaptive", 32)
        kept, mean_mass, worst, meet = greedy_allocation(
            layers, ad["total_kept"], 32)
        self.assertEqual(sum(kept), ad["total_kept"])
        self.assertTrue(all(k <= 32 for k in kept))
        # greedy dominates adaptive and equal-size fixed top-p on mean mass
        self.assertGreater(mean_mass, ad["mean_mass"])
        eq = equal_size_fixed_p(layers, 32, ad["total_kept"])
        self.assertGreater(mean_mass, eq[1]["mean_mass"])

    def test_greedy_bruteforce_small(self):
        # exhaustive check on 3 layers, n=5, cap=3, total=4
        rng = random.Random(5)
        layers = [random_layer(rng, 5, 0.5) for _ in range(3)]
        _, mean_mass, _, _ = greedy_allocation(layers, 4, 3)
        best = F(0)
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    if a + b + c <= 4:
                        m = sum(prefix_masses(layers[i])[k]
                                for i, k in enumerate((a, b, c))) / 3
                        best = max(best, m)
        self.assertEqual(mean_mass, best)

    def test_worst_layer_is_cap_bound_diffuse(self):
        layers = hetero_stack()
        worsts = {}
        for pol in ("fixed_budget", "fixed_topp", "adaptive"):
            worsts[pol] = min(policy_masses(layers, pol, 32))
        # the most diffuse layer hits the cap under every policy
        self.assertEqual(len(set(worsts.values())), 1)

    def test_equal_size_fixed_p_respects_total(self):
        layers = hetero_stack()
        ad = run_policy(layers, "adaptive", 32)
        p, res = equal_size_fixed_p(layers, 32, ad["total_kept"])
        self.assertLessEqual(res["total_kept"], ad["total_kept"])


if __name__ == "__main__":
    unittest.main()
