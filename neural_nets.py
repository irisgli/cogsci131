"""
CogSci 131 Neural Nets, Spring 26

1. Train a neural network to minimize cost, plot cost vs iteration, and compare predictions to real data
2. Replace sigmoid with ReLU, test different architectures, and compare convergence and performance
3. Interpolate between trained models to explore weight space and analyze how loss changes
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime_from_activation(a):
    return a * (1.0 - a)


def relu(z):
    return np.maximum(0.0, z)


def relu_prime_from_pre_activation(z):
    return (z > 0).astype(float)


def load_demo_data():
    x = np.array([[3, 5], [5, 1], [10, 1]], dtype=float)
    y = np.array([[75], [80], [93]], dtype=float)
    x = x / np.max(x, axis=0)
    y = y / 100.0
    return x, y


@dataclass
class TrainingResult:
    name: str
    model: object
    losses: list
    iterations: int
    final_loss: float
    predictions: np.ndarray


class NeuralNetwork:
    def __init__(self, layer_sizes, hidden_activation="sigmoid", seed=None):
        self.layer_sizes = layer_sizes
        self.hidden_activation = hidden_activation
        self.rng = np.random.default_rng(seed)
        self.weights = []
        self.biases = []

        for fan_in, fan_out in zip(layer_sizes[:-1], layer_sizes[1:]):
            if hidden_activation == "relu":
                scale = np.sqrt(2.0 / fan_in)
            else:
                scale = np.sqrt(1.0 / fan_in)
            self.weights.append(self.rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases.append(np.zeros((1, fan_out)))

    def _hidden_forward(self, z):
        return relu(z) if self.hidden_activation == "relu" else sigmoid(z)

    def _hidden_derivative(self, z, a):
        return relu_prime_from_pre_activation(z) if self.hidden_activation == "relu" else sigmoid_prime_from_activation(a)

    def forward(self, x):
        activations = [x]
        pre_activations = []
        current = x

        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = current @ w + b
            pre_activations.append(z)
            if i == len(self.weights) - 1:
                current = sigmoid(z)
            else:
                current = self._hidden_forward(z)
            activations.append(current)

        return activations[-1], activations, pre_activations

    def predict(self, x):
        return self.forward(x)[0]

    def cost(self, x, y):
        p = self.predict(x)
        return float(0.5 * np.mean((p - y) ** 2))

    def gradients(self, x, y):
        p, activations, pre_activations = self.forward(x)
        n = x.shape[0]

        gw = [np.zeros_like(w) for w in self.weights]
        gb = [np.zeros_like(b) for b in self.biases]

        delta = (p - y) * sigmoid_prime_from_activation(p)

        for i in reversed(range(len(self.weights))):
            gw[i] = activations[i].T @ delta / n
            gb[i] = np.mean(delta, axis=0, keepdims=True)
            if i > 0:
                delta = (delta @ self.weights[i].T) * self._hidden_derivative(pre_activations[i - 1], activations[i])

        return gw, gb

    def train(self, x, y, lr=1.0, target=1e-4, max_iter=20000):
        losses = []
        for _ in range(max_iter):
            loss = self.cost(x, y)
            losses.append(loss)
            if loss <= target:
                break
            gw, gb = self.gradients(x, y)
            for i in range(len(self.weights)):
                self.weights[i] -= lr * gw[i]
                self.biases[i] -= lr * gb[i]
        return losses

    def copy_parameters(self):
        return [w.copy() for w in self.weights], [b.copy() for b in self.biases]

    def set_parameters(self, weights, biases):
        self.weights = [w.copy() for w in weights]
        self.biases = [b.copy() for b in biases]


def run_experiment(name, hidden_sizes, activation, seed, lr, target, max_iter, x, y):
    layer_sizes = [x.shape[1], *hidden_sizes, y.shape[1]]
    model = NeuralNetwork(layer_sizes, activation, seed)
    losses = model.train(x, y, lr, target, max_iter)
    preds = model.predict(x)
    return TrainingResult(name, model, losses, len(losses), losses[-1], preds)


def plot_losses(results, path):
    plt.figure()
    for r in results:
        plt.plot(r.losses, label=r.name)
    plt.yscale("log")
    plt.legend()
    plt.savefig(path)
    plt.close()


def interpolate(a, b, alpha):
    wa, ba = a
    wb, bb = b
    return [(1 - alpha) * x + alpha * y for x, y in zip(wa, wb)], [(1 - alpha) * x + alpha * y for x, y in zip(ba, bb)]


def explore(x, y, path):
    m1 = NeuralNetwork([2, 3, 10, 1], "relu", 1)
    m2 = NeuralNetwork([2, 3, 10, 1], "relu", 2)
    m1.train(x, y, 0.05, 1e-4, 8000)
    m2.train(x, y, 0.05, 1e-4, 8000)

    p1 = m1.copy_parameters()
    p2 = m2.copy_parameters()
    probe = NeuralNetwork([2, 3, 10, 1], "relu", 0)

    alphas = np.linspace(0, 1, 100)
    costs = []

    for a in alphas:
        w, b = interpolate(p1, p2, a)
        probe.set_parameters(w, b)
        costs.append(probe.cost(x, y))

    plt.plot(alphas, costs)
    plt.savefig(path)
    plt.close()


def main():
    x, y = load_demo_data()

    results = [
        run_experiment("sigmoid [3]", [3], "sigmoid", 1, 1.0, 1e-4, 8000, x, y),
        run_experiment("relu [3]", [3], "relu", 2, 0.05, 1e-4, 8000, x, y),
        run_experiment("relu [3,3]", [3, 3], "relu", 3, 0.05, 1e-4, 8000, x, y),
        run_experiment("relu [3,10]", [3, 10], "relu", 4, 0.05, 1e-4, 8000, x, y),
    ]

    Path("outputs").mkdir(exist_ok=True)
    plot_losses(results, Path("outputs/loss.png"))
    explore(x, y, Path("outputs/interpolation.png"))


if __name__ == "__main__":
    main()
