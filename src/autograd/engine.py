"""
Autograd Engine: Reverse-Mode Automatic Differentiation for Scalar Computations.
Builds dynamically generated Directed Acyclic Graphs (DAG) and propagates gradients via Chain Rule.
"""

from __future__ import annotations

import math
from typing import Callable, List, Set, Tuple, Union


class Value:
    """Stores a single scalar value and its accumulated gradient."""

    def __init__(self, data: float, _children: Tuple[Value, ...] = (), _op: str = "", label: str = ""):
        if isinstance(data, bool):
            raise TypeError("Value data must be int or float, not bool")
        self.data: float = float(data)
        self.grad: float = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set[Value] = set(_children)
        self._op: str = _op
        self.label: str = label

    def __repr__(self) -> str:
        lbl = f" '{self.label}'" if self.label else ""
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f}{lbl})"

    def __add__(self, other: Union[Value, float, int]) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward() -> None:
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Union[Value, float, int]) -> Value:
        return self + other

    def __mul__(self, other: Union[Value, float, int]) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward() -> None:
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Union[Value, float, int]) -> Value:
        return self * other

    def __pow__(self, other: Union[int, float]) -> Value:
        if isinstance(other, bool) or not isinstance(other, (int, float)):
            raise TypeError("only int/float powers supported")
        if not math.isfinite(other):
            raise ValueError("exponent must be finite")
        if self.data == 0.0 and other < 0:
            raise ZeroDivisionError("0.0 cannot be raised to a negative power")
        if self.data < 0.0 and not float(other).is_integer():
            raise ValueError("negative base cannot be raised to a non-integer power")
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward() -> None:
            if other == 0:
                return
            if self.data == 0.0 and other < 1:
                raise ZeroDivisionError("gradient of x**p is undefined at x=0 for p < 1")
            self.grad += (other * (self.data ** (other - 1))) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Union[Value, float, int]) -> Value:
        return self + (-other)

    def __rsub__(self, other: Union[Value, float, int]) -> Value:
        return other + (-self)

    def __truediv__(self, other: Union[Value, float, int]) -> Value:
        other_val = other if isinstance(other, Value) else Value(other)
        if other_val.data == 0.0:
            raise ZeroDivisionError("division by zero")
        return self * (other_val**-1)

    def __rtruediv__(self, other: Union[Value, float, int]) -> Value:
        if self.data == 0.0:
            raise ZeroDivisionError("division by zero")
        return other * (self**-1)

    def relu(self) -> Value:
        """Rectified Linear Unit activation."""
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")

        def _backward() -> None:
            self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        """Hyperbolic tangent activation."""
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            self.grad += (1.0 - t**2) * out.grad

        out._backward = _backward
        return out

    def sigmoid(self) -> Value:
        """Numerically stable sigmoid logistic activation."""
        if self.data >= 0.0:
            s = 1.0 / (1.0 + math.exp(-self.data))
        else:
            z = math.exp(self.data)
            s = z / (1.0 + z)
        out = Value(s, (self,), "sigmoid")

        def _backward() -> None:
            self.grad += (s * (1.0 - s)) * out.grad

        out._backward = _backward
        return out

    def exp(self) -> Value:
        """Exponential function e^x."""
        e = math.exp(self.data)
        out = Value(e, (self,), "exp")

        def _backward() -> None:
            self.grad += e * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        """Natural logarithm ln(x)."""
        if self.data <= 0.0:
            raise ValueError("log input must be positive")
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        """Propagate gradients backward through the full computation graph using iterative topological sort."""
        topo: List[Value] = []
        visited: Set[Value] = set()
        stack: List[Tuple[Value, bool]] = [(self, False)]

        while stack:
            node, expanded = stack.pop()
            if expanded:
                topo.append(node)
                continue
            if node in visited:
                continue
            visited.add(node)
            stack.append((node, True))
            for child in node._prev:
                if child not in visited:
                    stack.append((child, False))

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
