"""Diamond DAG fan-out, deep-chain iterative backward, numerical stability, and demo tests."""

from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autograd.engine import Value
from autograd.nn import MLP, Adam, DataLoader, Neuron, SGD, bce_loss, mse_loss


class TestDiamondDagAndHardening(unittest.TestCase):
    def test_diamond_dag_gradient_matches_finite_difference(self) -> None:
        def run(x_val: float, y_val: float) -> tuple[Value, Value, Value]:
            x = Value(x_val)
            y = Value(y_val)
            left = (x * y + x).tanh()
            right = (x * x - y).relu() + (y * 0.5).exp()
            out = (left * right) + (left + right) * 0.25
            return x, y, out

        x, y, out = run(1.2, -0.4)
        out.backward()

        eps = 1e-6
        _, _, f_xp = run(1.2 + eps, -0.4)
        _, _, f_xm = run(1.2 - eps, -0.4)
        num_dx = (f_xp.data - f_xm.data) / (2.0 * eps)

        _, _, f_yp = run(1.2, -0.4 + eps)
        _, _, f_ym = run(1.2, -0.4 - eps)
        num_dy = (f_yp.data - f_ym.data) / (2.0 * eps)

        self.assertTrue(math.isclose(x.grad, num_dx, rel_tol=1e-5, abs_tol=1e-6))
        self.assertTrue(math.isclose(y.grad, num_dy, rel_tol=1e-5, abs_tol=1e-6))

    def test_deep_chain_backward_avoids_recursion_error(self) -> None:
        x = Value(0.1)
        cur = x
        for _ in range(1500):
            cur = cur + 0.001
        cur.backward()
        self.assertAlmostEqual(x.grad, 1.0, places=6)

    def test_sigmoid_extreme_values_no_overflow(self) -> None:
        neg = Value(-1000.0).sigmoid()
        pos = Value(1000.0).sigmoid()
        self.assertEqual(neg.data, 0.0)
        self.assertEqual(pos.data, 1.0)
        neg.backward()
        pos.backward()
        self.assertTrue(math.isfinite(neg.grad) and math.isfinite(pos.grad))

    def test_zero_power_and_domain_guards(self) -> None:
        x = Value(0.0)
        z = x**0
        z.backward()
        self.assertEqual(z.data, 1.0)
        self.assertEqual(x.grad, 0.0)

        with self.assertRaises(ZeroDivisionError):
            _ = Value(1.0) / Value(0.0)
        with self.assertRaises(ValueError):
            _ = Value(0.0).log()
        with self.assertRaises(TypeError):
            _ = Value(True)
        with self.assertRaises(TypeError):
            _ = Value(2.0) ** True

    def test_nn_validation_guards(self) -> None:
        n = Neuron(2, act="relu")
        with self.assertRaises(ValueError):
            n([1.0])
        with self.assertRaises(ValueError):
            Neuron(0)
        with self.assertRaises(ValueError):
            Neuron(2, act="gelu")
        with self.assertRaises(ValueError):
            MLP(2, [])
        with self.assertRaises(ValueError):
            mse_loss([], [])
        with self.assertRaises(ValueError):
            bce_loss([Value(0.5)], [1.0, 0.0])
        with self.assertRaises(ValueError):
            DataLoader([[1.0]], [1.0], batch_size=0)
        with self.assertRaises(ValueError):
            SGD([], lr=0.0)
        with self.assertRaises(ValueError):
            Adam([], beta1=1.0)

    def test_train_demo_runs_without_pythonpath(self) -> None:
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        proc = subprocess.run(
            [sys.executable, "examples/train_demo.py"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("100% classification accuracy", proc.stdout)

    def test_negative_base_fractional_and_nonfinite_power_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            _ = Value(-2.0) ** 0.5
        with self.assertRaises(ValueError):
            _ = Value(2.0) ** float("nan")
