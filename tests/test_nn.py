"""
Unit and convergence tests for Neural Network layers (MLP training on non-linear XOR).
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from autograd.engine import Value
from autograd.nn import MLP, Adam


class TestNeuralNetwork(unittest.TestCase):

    def setUp(self):
        random.seed(42)

    def test_mlp_xor_convergence(self):
        """Train a 2-4-1 MLP to solve the non-linear XOR problem to 100% accuracy."""
        # XOR dataset: (x1, x2) -> y
        # Target labels: -1.0 for False, 1.0 for True
        xs = [
            [2.0, 3.0],
            [3.0, -1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ]
        ys = [1.0, -1.0, -1.0, 1.0]

        # 2 inputs, 1 hidden layer with 4 neurons, 1 output neuron
        model = MLP(2, [4, 1], act="tanh")
        optimizer = Adam(model.parameters(), lr=0.1)

        # Training loop
        initial_loss = 0.0
        final_loss = 0.0

        for epoch in range(120):
            # Forward pass
            ypred = [model(x) for x in xs]
            loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

            if epoch == 0:
                initial_loss = loss.data

            # Backward pass
            model.zero_grad()
            loss.backward()

            # Optimizer step
            optimizer.step()

            final_loss = loss.data

        # Assert loss decreased significantly
        self.assertLess(final_loss, 0.05)
        self.assertLess(final_loss, initial_loss)

        # Assert correct sign predictions
        for x, ygt in zip(xs, ys):
            pred = model(x)
            pred_sign = 1.0 if pred.data > 0 else -1.0
            self.assertEqual(pred_sign, ygt, f"Failed prediction on input {x}: got {pred.data}, expected {ygt}")


if __name__ == "__main__":
    unittest.main()

