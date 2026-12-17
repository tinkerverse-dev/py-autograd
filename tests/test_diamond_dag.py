"""Verify gradient accumulation across shared nodes in a diamond computation graph."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autograd.engine import Value


class TestDiamondDAG(unittest.TestCase):
    def test_diamond_graph_accumulates_gradients_and_matches_finite_diff(self) -> None:
        def forward_fn(x_val: float, y_val: float):
            x = Value(x_val)
            y = Value(y_val)
            left = (x * y).tanh()
            right = (x + y) ** 2
            out = (left + right) * (x - y)
            return x, y, out

        x, y, out = forward_fn(1.2, -0.4)
        out.backward()

        eps = 1e-6
        _, _, f_xp = forward_fn(1.2 + eps, -0.4)
        _, _, f_xm = forward_fn(1.2 - eps, -0.4)
        num_dx = (f_xp.data - f_xm.data) / (2.0 * eps)

        _, _, f_yp = forward_fn(1.2, -0.4 + eps)
        _, _, f_ym = forward_fn(1.2, -0.4 - eps)
        num_dy = (f_yp.data - f_ym.data) / (2.0 * eps)

        self.assertTrue(math.isclose(x.grad, num_dx, rel_tol=1e-5, abs_tol=1e-6))
        self.assertTrue(math.isclose(y.grad, num_dy, rel_tol=1e-5, abs_tol=1e-6))
