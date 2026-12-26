# py-autograd

[![CI](https://github.com/tinkerverse-dev/py-autograd/actions/workflows/ci.yml/badge.svg)](https://github.com/tinkerverse-dev/py-autograd/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A scalar reverse-mode automatic differentiation engine and lightweight MLP library built from scratch in pure Python using only the standard library.

`Value` nodes record scalar arithmetic, power, exponential, logarithm, ReLU, tanh, and numerically stable sigmoid operations into a dynamic directed acyclic graph (DAG). Calling `backward()` runs an iterative topological traversal to accumulate exact partial derivatives across arbitrary fan-out paths and deep computation chains without hitting recursion limits.

## Architecture

```text
Scalar Inputs (Value)
   |
   v
engine.py  --> Dynamic DAG of Value(data, grad, _prev, _backward)
   |             ops: +, -, *, /, **, exp, log, relu, tanh, stable sigmoid
   |             backward(): iterative DFS topological sort + reverse chain rule
   v
nn.py      --> Module -> Neuron -> Layer -> MLP
                 Losses: mse_loss / MSELoss, bce_loss / BCELoss
                 Optimizers: SGD, Adam (with optional L2 weight decay)
                 Batching: DataLoader (seeded shuffle & slicing)
```

```text
src/autograd/
|-- engine.py       # Scalar Value node, dynamic DAG construction, iterative reverse-mode AD
`-- nn.py           # Neuron, Layer, MLP, SGD, Adam, MSE/BCE losses, and DataLoader
examples/
`-- train_demo.py   # Standalone XOR MLP training demo with ASCII loss curve
```

## Quick Start

Run the unit, numerical gradient-check, and convergence test suite:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run the standalone training demo (resolves `src/` automatically):

```bash
python examples/train_demo.py
```

Sample output excerpt:

```text
[*] Architecture: MLP(2 -> [4, 4] -> 1)
[*] Total Trainable Parameters: 37
Epoch   1/100 | Loss: 5.4627 | ...
Epoch 100/100 | Loss: 0.0005 | ...
[SUCCESS] Model achieved 100% classification accuracy on XOR problem!
```

## Programmatic Usage

```python
from autograd import Value, MLP, Adam, mse_loss

x = Value(1.2)
y = Value(-0.4)
out = (x * y + x.tanh()) ** 2
out.backward()
print(x.grad, y.grad)
```

## Design Trade-Offs and Scope

- **Scalar DAG instead of tensors**: Every operation operates on Python floats rather than vectorized NumPy arrays so each forward link and local derivative is explicit and easy to inspect.
- **Iterative topological sort**: `Value.backward()` uses an explicit stack rather than recursive DFS so deep computation chains (>1,000 nodes) differentiate without `RecursionError`.
- **Numerically stable primitives**: `sigmoid()` splits positive/negative branches to avoid `math.exp()` overflow, `bce_loss()` clamps probabilities to `[eps, 1 - eps]`, and invalid domain inputs (`log(<= 0)`, division by zero, mismatched input lengths) raise `ValueError` or `ZeroDivisionError`.
- **CPU-only educational scope**: GPU acceleration, broadcasting, and reverse-mode higher-order derivatives (Hessian-vector products) are outside scope.

## License

MIT License. See [LICENSE](LICENSE).
