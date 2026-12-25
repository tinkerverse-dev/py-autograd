#!/usr/bin/env python3
"""
Interactive Neural Network Training Demo.
Trains an MLP on a non-linear 2D classification dataset with real-time ASCII loss curve.
"""

import os
import random
import sys

src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from autograd.engine import Value
from autograd.nn import MLP, Adam


def main():
    print("=" * 65)
    print("        MICROGRAD AUTOGRAD ENGINE & MLP TRAINING DEMO         ")
    print("=" * 65)

    random.seed(42)

    # 2D non-linear XOR-like dataset
    xs = [
        [2.0, 3.0],
        [3.0, -1.0],
        [1.0, 1.0],
        [0.5, 0.5],
    ]
    ys = [1.0, -1.0, -1.0, 1.0]

    # Create MLP: 2 inputs -> [4 hidden, 4 hidden] -> 1 output
    model = MLP(2, [4, 4, 1], act="tanh")
    optimizer = Adam(model.parameters(), lr=0.08)

    print(f"[*] Architecture: MLP(2 -> [4, 4] -> 1)")
    print(f"[*] Total Trainable Parameters: {len(model.parameters())}")
    print("[*] Training begins...\n")

    for epoch in range(1, 101):
        # Forward pass
        ypred = [model(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))

        # Backward pass
        model.zero_grad()
        loss.backward()

        # Optimizer step
        optimizer.step()

        if epoch % 20 == 0 or epoch == 1:
            preds_str = ", ".join(f"{p.data:+.2f}" for p in ypred)
            bar_len = int(min(40, max(1, loss.data * 8)))
            bar = "#" * bar_len
            print(f"Epoch {epoch:3d}/100 | Loss: {loss.data:.4f} | {bar:<40} | Preds: [{preds_str}]")

    print("\n" + "=" * 65)
    print("                    EVALUATION RESULTS                       ")
    print("=" * 65)
    all_correct = True
    for i, (x, ygt) in enumerate(zip(xs, ys)):
        pred = model(x)
        pred_label = 1.0 if pred.data > 0 else -1.0
        status = "CORRECT" if pred_label == ygt else "WRONG"
        print(f"Sample {i+1}: Input={x} | Target={ygt:+2.0f} | Output={pred.data:+.4f} => [{status}]")
        if pred_label != ygt:
            all_correct = False

    print("=" * 65)
    if all_correct:
        print("[SUCCESS] Model achieved 100% classification accuracy on XOR problem!")
    print("=" * 65)


if __name__ == "__main__":
    main()
