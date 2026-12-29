import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator_ver2.error_estimation import refined_average_error


class RefinedAverageErrorTests(unittest.TestCase):
    def test_accepts_python_lists_and_counts_multiple_errors_per_basis(self):
        # 4 rectilinear bits (indices 0, 2, 4, 6) and 4 diagonal bits (indices 1, 3, 5, 7)
        basis = [0, 1, 0, 1, 0, 1, 0, 1]
        alice_bits = [0, 1, 1, 0, 1, 1, 0, 0]
        # Rectilinear published (0, 2, 4): 2 of 3 differ -> e1 = 2/3
        # Diagonal published (1, 3): 2 of 2 differ -> e2 = 1.0
        # Unpublished indices in original order: [5, 6, 7]
        bob_bits = [1, 0, 0, 1, 1, 1, 0, 1]
        fixed_random = np.array([0.1, 0.1, 0.2, 0.2, 0.3, 0.9, 0.8, 0.9])

        with patch("numpy.random.uniform", return_value=fixed_random):
            result = refined_average_error(
                rect_prob=0.75,
                rect_pub_prob=0.5,
                diag_pub_prob=0.5,
                alice_bits=alice_bits,
                bob_bits=bob_bits,
                basis=basis,
            )

        p = 0.75
        expected_e = (p ** 2 * (2 / 3) + (1 - p) ** 2 * 1.0) / (p ** 2 + (1 - p) ** 2)
        self.assertAlmostEqual(result["error estimator"], expected_e)
        self.assertEqual(result["number of published bits"], 5)
        self.assertEqual(result["alice key"], [1, 0, 0])
        self.assertEqual(result["bob key"], [1, 0, 1])

    def test_preserves_interleaved_key_order_for_unpublished_bits(self):
        basis = [1, 0, 1, 0, 1, 0]
        alice_bits = [1, 0, 1, 1, 0, 0]
        bob_bits = [1, 0, 0, 1, 0, 1]
        # Publish only index 2 (diag); keep [0, 1, 3, 4, 5] in exact interleaved order
        fixed_random = np.array([0.9, 0.9, 0.1, 0.9, 0.9, 0.9])

        with patch("numpy.random.uniform", return_value=fixed_random):
            result = refined_average_error(
                rect_prob=0.5,
                rect_pub_prob=0.5,
                diag_pub_prob=0.5,
                alice_bits=alice_bits,
                bob_bits=bob_bits,
                basis=basis,
            )

        self.assertEqual(result["alice key"], [1, 0, 1, 0, 0])
        self.assertEqual(result["bob key"], [1, 0, 1, 0, 1])
        self.assertEqual(result["number of published bits"], 1)
        self.assertAlmostEqual(result["error estimator"], 0.5)

    def test_zero_published_bits_returns_zero_error_and_full_keys(self):
        basis = np.array([0, 1, 0, 1])
        alice_bits = np.array([1, 0, 1, 1])
        bob_bits = np.array([0, 1, 0, 0])

        result = refined_average_error(
            rect_prob=0.5,
            rect_pub_prob=0.0,
            diag_pub_prob=0.0,
            alice_bits=alice_bits,
            bob_bits=bob_bits,
            basis=basis,
        )

        self.assertEqual(result["error estimator"], 0.0)
        self.assertEqual(result["number of published bits"], 0)
        self.assertEqual(result["alice key"], [1, 0, 1, 1])
        self.assertEqual(result["bob key"], [0, 1, 0, 0])

    def test_mismatched_input_lengths_raise_value_error(self):
        with self.assertRaises(ValueError):
            refined_average_error(0.5, 0.2, 0.2, [0, 1], [0], [0, 1])


if __name__ == "__main__":
    unittest.main()
