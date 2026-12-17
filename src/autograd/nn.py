"""
Neural Network Modules, Layers, Multi-Layer Perceptrons (MLP), and Optimizers.
"""

from __future__ import annotations
import math
import random
from typing import List, Union
from .engine import Value


class Module:
    """Base class for all neural network modules."""

    def zero_grad(self) -> None:
        """Reset gradients of all parameters to zero."""
        for p in self.parameters():
            p.grad = 0.0

    def parameters(self) -> List[Value]:
        return []


class Neuron(Module):
    """A single artificial neuron with weights, bias, and non-linear activation."""

    def __init__(self, nin: int, nonlin: bool = True, act: str = "tanh"):
        # Xavier/He-like initialization
        std = math.sqrt(2.0 / nin)
        self.w = [Value(random.gauss(0, std)) for _ in range(nin)]
        self.b = Value(0.0)
        self.nonlin = nonlin
        self.act = act

    def __call__(self, x: List[Union[Value, float]]) -> Value:
        # Compute w * x + b
        act_val = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        if not self.nonlin:
            return act_val
        if self.act == "relu":
            return act_val.relu()
        elif self.act == "sigmoid":
            return act_val.sigmoid()
        else:
            return act_val.tanh()

    def parameters(self) -> List[Value]:
        return self.w + [self.b]


class Layer(Module):
    """A layer of neurons."""

    def __init__(self, nin: int, nout: int, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x: List[Union[Value, float]]) -> Union[Value, List[Value]]:
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self) -> List[Value]:
        return [p for n in self.neurons for p in n.parameters()]


class MLP(Module):
    """Multi-Layer Perceptron (feedforward neural network)."""

    def __init__(self, nin: int, nouts: List[int], act: str = "tanh"):
        sz = [nin] + nouts
        self.layers = []
        for i in range(len(nouts)):
            is_last = i == len(nouts) - 1
            # Last layer typically has no activation unless specified
            self.layers.append(
                Layer(sz[i], sz[i + 1], nonlin=not is_last, act=act)
            )

    def __call__(self, x: List[Union[Value, float]]) -> Union[Value, List[Value]]:
        for layer in self.layers:
            x = layer(x if isinstance(x, list) else [x])
        return x

    def parameters(self) -> List[Value]:
        return [p for layer in self.layers for p in layer.parameters()]


class SGD:
    """Stochastic Gradient Descent optimizer with optional L2 weight decay."""

    def __init__(self, parameters: List[Value], lr: float = 0.01, weight_decay: float = 0.0):
        self.parameters = parameters
        self.lr = lr
        self.weight_decay = weight_decay

    def step(self) -> None:
        for p in self.parameters:
            grad = p.grad
            if self.weight_decay != 0.0:
                grad += self.weight_decay * p.data
            p.data -= self.lr * grad


class Adam:
    """Adam optimizer with bias-corrected first and second moments and optional L2 weight decay."""

    def __init__(
        self,
        parameters: List[Value],
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.m = [0.0 for _ in parameters]
        self.v = [0.0 for _ in parameters]
        self.t = 0

    def step(self) -> None:
        self.t += 1
        for i, p in enumerate(self.parameters):
            g = p.grad
            if self.weight_decay != 0.0:
                g += self.weight_decay * p.data
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g**2)

            m_hat = self.m[i] / (1 - self.beta1**self.t)
            v_hat = self.v[i] / (1 - self.beta2**self.t)

            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)


def mse_loss(predictions: List[Value], targets: List[Union[Value, float]]) -> Value:
    """Mean Squared Error Loss."""
    assert len(predictions) == len(targets), "predictions and targets must have same length"
    losses = [(p - t)**2 for p, t in zip(predictions, targets)]
    return sum(losses) * (1.0 / len(predictions))


class MSELoss:
    """Mean Squared Error Loss criterion."""

    def __call__(self, predictions: List[Value], targets: List[Union[Value, float]]) -> Value:
        return mse_loss(predictions, targets)


def bce_loss(predictions: List[Value], targets: List[Union[Value, float]], eps: float = 1e-7) -> Value:
    """Binary Cross Entropy Loss with epsilon numerical stabilization."""
    assert len(predictions) == len(targets), "predictions and targets must have same length"
    losses = []
    for p, y in zip(predictions, targets):
        y_val = y.data if isinstance(y, Value) else float(y)
        # Numerical guard: clamp probability inside [eps, 1 - eps]
        safe_p = p
        if p.data < eps:
            safe_p = Value(eps)
        elif p.data > (1.0 - eps):
            safe_p = Value(1.0 - eps)

        term = y_val * safe_p.log() + (1.0 - y_val) * (1.0 - safe_p).log()
        losses.append(-term)
    return sum(losses) * (1.0 / len(predictions))


class BCELoss:
    """Binary Cross Entropy Loss criterion."""

    def __init__(self, eps: float = 1e-7):
        self.eps = eps

    def __call__(self, predictions: List[Value], targets: List[Union[Value, float]]) -> Value:
        return bce_loss(predictions, targets, eps=self.eps)


class DataLoader:
    """Mini-batch data loader with shuffling and batch slicing."""

    def __init__(
        self,
        data: List[List[float]],
        labels: List[Union[float, List[float]]],
        batch_size: int = 32,
        shuffle: bool = True,
        seed: Union[int, None] = None,
    ):
        assert len(data) == len(labels), "data and labels must have same length"
        self.data = data
        self.labels = labels
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = random.Random(seed) if seed is not None else random

    def __len__(self) -> int:
        return math.ceil(len(self.data) / self.batch_size)

    def __iter__(self):
        n = len(self.data)
        indices = list(range(n))
        if self.shuffle:
            self.rng.shuffle(indices)

        for i in range(0, n, self.batch_size):
            batch_indices = indices[i : i + self.batch_size]
            batch_data = [self.data[idx] for idx in batch_indices]
            batch_labels = [self.labels[idx] for idx in batch_indices]
            yield batch_data, batch_labels

