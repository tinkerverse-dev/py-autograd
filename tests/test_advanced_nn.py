import unittest
import os
import sys
import math

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from autograd import Value, MLP, SGD, Adam, MSELoss, BCELoss, mse_loss, bce_loss, DataLoader


class TestAdvancedNN(unittest.TestCase):
    def test_value_log_and_backward(self):
        # f(x) = log(x) * 3
        # f'(x) = 3 / x
        x = Value(2.5)
        y = x.log() * 3.0
        y.backward()

        self.assertAlmostEqual(y.data, math.log(2.5) * 3.0, places=6)
        self.assertAlmostEqual(x.grad, 3.0 / 2.5, places=6)

    def test_mse_loss(self):
        preds = [Value(1.0), Value(2.0), Value(3.0)]
        targets = [1.5, 2.0, 2.5]
        # errors: (-0.5)^2 = 0.25, (0)^2 = 0.0, (0.5)^2 = 0.25 -> sum = 0.5 -> mean = 0.5 / 3 = 1/6
        loss = mse_loss(preds, targets)
        loss.backward()

        expected_loss = 0.5 / 3.0
        self.assertAlmostEqual(loss.data, expected_loss, places=6)

        # dLoss / d(p_0) = 2 * (1.0 - 1.5) / 3 = -1.0 / 3
        self.assertAlmostEqual(preds[0].grad, -1.0 / 3.0, places=6)
        self.assertAlmostEqual(preds[1].grad, 0.0, places=6)
        self.assertAlmostEqual(preds[2].grad, 1.0 / 3.0, places=6)

    def test_bce_loss(self):
        preds = [Value(0.8), Value(0.2)]
        targets = [1.0, 0.0]
        criterion = BCELoss()
        loss = criterion(preds, targets)
        loss.backward()

        # loss = - (1 * ln(0.8) + 1 * ln(0.8)) / 2 = - ln(0.8) = 0.22314
        expected = -math.log(0.8)
        self.assertAlmostEqual(loss.data, expected, places=5)
        # dLoss / dp for y=1: -1 / (N * p) = -1 / (2 * 0.8) = -0.625
        self.assertAlmostEqual(preds[0].grad, -1.0 / (2.0 * 0.8), places=5)
        # dLoss / dp for y=0: 1 / (N * (1 - p)) = 1 / (2 * 0.8) = 0.625
        self.assertAlmostEqual(preds[1].grad, 1.0 / (2.0 * 0.8), places=5)

    def test_weight_decay_regularization(self):
        # 1. SGD with weight decay
        w = Value(2.0)
        w.grad = 0.5
        opt = SGD([w], lr=0.1, weight_decay=0.01)
        # effective grad = 0.5 + 0.01 * 2.0 = 0.52
        # w.data = 2.0 - 0.1 * 0.52 = 2.0 - 0.052 = 1.948
        opt.step()
        self.assertAlmostEqual(w.data, 1.948, places=6)

        # 2. Adam with weight decay
        w_adam = Value(1.5)
        w_adam.grad = 0.2
        opt_adam = Adam([w_adam], lr=0.05, weight_decay=0.01)
        opt_adam.step()
        self.assertLess(w_adam.data, 1.5)

    def test_data_loader(self):
        data = [[float(i), float(i * 2)] for i in range(10)]
        labels = [float(i % 2) for i in range(10)]

        loader = DataLoader(data, labels, batch_size=4, shuffle=True, seed=42)
        self.assertEqual(len(loader), 3)  # 10 items with batch size 4 -> 3 batches (4, 4, 2)

        batches = list(loader)
        self.assertEqual(len(batches), 3)
        self.assertEqual(len(batches[0][0]), 4)
        self.assertEqual(len(batches[1][0]), 4)
        self.assertEqual(len(batches[2][0]), 2)

        # All items present across batches
        flattened_items = [item[0] for batch_x, _ in batches for item in batch_x]
        self.assertEqual(sorted(flattened_items), [float(i) for i in range(10)])


if __name__ == "__main__":
    unittest.main()

