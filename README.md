# py-autograd

A scalar reverse-mode automatic differentiation engine and small MLP neural network library built from scratch in pure Python 3.11.

`Value` nodes record arithmetic, power, exponential, tanh, and ReLU operations into a dynamic directed acyclic graph (DAG), then execute reverse topological traversal (`backward()`) to accumulate partial derivatives across arbitrary fan-out paths.

## Architecture

```text
src/autograd/
|-- engine.py   # Scalar Value node, dynamic DAG links, and reverse-mode backward pass
`-- nn.py       # Neuron, Layer, and MLP classes with parameter management
examples/
`-- train_demo.py
```

## Quick Start

```bash
python -m unittest discover -s tests -v
PYTHONPATH=src python examples/train_demo.py
```

## Scope Boundaries

The engine operates on scalar Python floats rather than vectorized multidimensional arrays so every backpropagation edge is explicit and inspectable.

## License

MIT License. See [LICENSE](LICENSE).
