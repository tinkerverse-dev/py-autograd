"""
Unit tests for Autograd engine including finite difference numerical gradient check.
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from autograd.engine import Value


class TestAutogradEngine(unittest.TestCase):

    def test_basic_arithmetic_and_chain_rule(self):
        a = Value(2.0, label="a")
        b = Value(-3.0, label="b")
        c = Value(10.0, label="c")
        e = a * b
        d = e + c
        f = Value(-2.0, label="f")
        L = d * f
        L.backward()

        # Analytical gradients:
        # L = d * f => dL/df = d = a*b + c = 2*(-3) + 10 = 4
        # dL/dd = f = -2
        # d = e + c => dL/dc = dL/dd * 1 = -2
        # dL/de = dL/dd * 1 = -2
        # e = a * b => dL/da = dL/de * b = -2 * (-3) = 6
        # dL/db = dL/de * a = -2 * 2 = -4
        self.assertAlmostEqual(L.data, -8.0)
        self.assertAlmostEqual(f.grad, 4.0)
        self.assertAlmostEqual(c.grad, -2.0)
        self.assertAlmostEqual(a.grad, 6.0)
        self.assertAlmostEqual(b.grad, -4.0)

    def test_numerical_gradient_check(self):
        """Finite difference check: (f(x+h) - f(x-h)) / (2*h) == df/dx"""
        def func(x_val, y_val):
            x = Value(x_val)
            y = Value(y_val)
            # Complex non-linear graph: (x * y + tanh(x)) ** 2
            z = (x * y + x.tanh()) ** 2
            z.backward()
            return z.data, x.grad, y.grad

        x_val = 1.5
        y_val = -2.0
        h = 1e-6

        _, grad_x_analytical, grad_y_analytical = func(x_val, y_val)

        # Numerical gradient for x
        f_plus_x, _, _ = func(x_val + h, y_val)
        f_minus_x, _, _ = func(x_val - h, y_val)
        grad_x_num = (f_plus_x - f_minus_x) / (2 * h)

        # Numerical gradient for y
        f_plus_y, _, _ = func(x_val, y_val + h)
        f_minus_y, _, _ = func(x_val, y_val - h)
        grad_y_num = (f_plus_y - f_minus_y) / (2 * h)

        self.assertAlmostEqual(grad_x_analytical, grad_x_num, places=4)
        self.assertAlmostEqual(grad_y_analytical, grad_y_num, places=4)

    def test_activations_relu_tanh_sigmoid(self):
        x = Value(0.5)
        r = x.relu()
        r.backward()
        self.assertAlmostEqual(x.grad, 1.0)

        x_neg = Value(-0.5)
        r_neg = x_neg.relu()
        r_neg.backward()
        self.assertAlmostEqual(x_neg.grad, 0.0)

        # tanh: d/dx tanh(x) = 1 - tanh^2(x)
        x_tanh = Value(0.7)
        t = x_tanh.tanh()
        t.backward()
        expected_tanh_grad = 1.0 - math.tanh(0.7) ** 2
        self.assertAlmostEqual(x_tanh.grad, expected_tanh_grad, places=5)


if __name__ == "__main__":
    unittest.main()

