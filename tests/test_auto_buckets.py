"""CPU checks for planning graph shapes from per-rank batch counts."""

from __future__ import annotations

import unittest

import numpy as np

from rune.datasets.auto_buckets import plan_buckets


def first_fit(buckets, shape):
    for bucket in buckets:
        if all(used <= cap for used, cap in zip(shape, bucket)):
            return bucket
    return None


class AutoBucketTests(unittest.TestCase):
    def test_budget_alignment_and_order_independence(self):
        # Counts from batches of eight periodic structures at 6/5 A cutoffs.
        rows = [
            (96, 2946, 1660),
            (96, 2976, 1716),
            (126, 4314, 2484),
            (108, 3460, 1986),
            (96, 3320, 1968),
            (96, 2998, 1708),
            (168, 6366, 3668),
            (102, 3194, 1892),
            (96, 2710, 1598),
            (114, 4488, 2544),
            (96, 3130, 1842),
            (123, 5184, 2924),
        ]
        for limit in (1, 2, 6, 20):
            with self.subTest(limit=limit):
                plan = plan_buckets(rows, max_buckets=limit)
                self.assertEqual(
                    plan, plan_buckets(np.array(rows[::-1]), max_buckets=limit)
                )
                self.assertLessEqual(len(plan), limit)
                self.assertEqual(len(set(plan)), len(plan))
                for atoms, radial, angular in plan:
                    self.assertEqual((atoms + 1) % 8, 0)
                    self.assertEqual(radial % 64, 0)
                    self.assertEqual(angular % 64, 0)
                for row in rows:
                    self.assertIsNotNone(first_fit(plan, row))
                for cap, observed in zip(plan[-1], zip(*rows)):
                    self.assertGreaterEqual(5 * cap, 6 * max(observed))

    def test_joint_tail_and_frequent_shapes(self):
        # Distinct batches set the three maxima. A single scalar size or
        # independent quantile cutoffs would waste slots or miss one of them.
        rows = [(95, 8192, 2304), (207, 4096, 3072), (143, 6528, 3968)]
        plan = plan_buckets(rows * 20, max_buckets=4)
        for row in rows:
            self.assertEqual(first_fit(plan, row), row)
        self.assertEqual(first_fit(plan, (220, 9000, 4400)), plan[-1])

        small, large = (95, 2048, 1024), (207, 8192, 3072)
        plan = plan_buckets([small] * 64 + [large] * 2, max_buckets=2)
        self.assertEqual(first_fit(plan, small), small)
        self.assertEqual(first_fit(plan, large), plan[-1])

    def test_isolated_extremes_do_not_reserve_giant_graphs(self):
        regular = [(80, 3200, 1536), (120, 4608, 2624)] * 8
        for extreme in [(2000, 4500, 1800), (90, 500000, 1500), (90, 5000, 60000)]:
            plan = plan_buckets([*regular, extreme])
            self.assertEqual(plan, plan_buckets(regular))
            self.assertIsNone(first_fit(plan, extreme))

    def test_empty_edges_duplicates_and_small_inputs(self):
        self.assertEqual(plan_buckets([]), ())
        empty = [(0, 0, 0), (1000, 0, 3200), (500, 12000, 0)]
        self.assertEqual(plan_buckets(empty), ())
        self.assertEqual(plan_buckets([(8, 16, 16)], max_buckets=0), ())
        row = (8, 16, 16)
        # One extra atom is still needed for an exactly aligned real count.
        self.assertEqual(plan_buckets([row]), ((15, 64, 64),))
        self.assertEqual(plan_buckets([row] * 100 + empty), plan_buckets([row]))

    def test_invalid_counts_and_budget(self):
        for shape in [(1, 2), (1, -1, 1), (1, 1, 1.1), (True, 2, 3)]:
            with self.assertRaises(ValueError):
                plan_buckets([shape])
        for limit in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                plan_buckets([], max_buckets=limit)


if __name__ == "__main__":
    unittest.main()
