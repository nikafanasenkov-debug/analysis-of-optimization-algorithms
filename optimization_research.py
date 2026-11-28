"""
Сравнительный анализ алгоритмов оптимизации при обучении ML-моделей.

Реализовано:
1. Синтетические функции: QuadraticBowl, Rosenbrock, Rastrigin.
2. Оптимизаторы на NumPy: GD, SGD+Momentum, Adam, GA.
3. Обёртка L-BFGS через scipy.optimize.
4. MLP-классификация на PyTorch: make_moons, BCEWithLogitsLoss, L2.
5. Эксперименты и визуализация.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
from torch import nn


Vector = NDArray[np.float64]
LossHistory = List[float]
Trajectory = List[Vector]


# =============================================================================
# 1. Синтетические тестовые функции
# =============================================================================


class TestFunction:
    """Базовый интерфейс тестовой функции."""

    name: str = "TestFunction"
    x_star: Vector
    f_star: float
    bounds: Optional[Tuple[Tuple[float, float], ...]] = None

    def __call__(self, x: Vector) -> float:
        raise NotImplementedError

    def grad(self, x: Vector) -> Vector:
        raise NotImplementedError


class QuadraticBowl(TestFunction):
    """
    Квадратичный овраг:
        f(x, y) = 0.5 * x^2 + 10 * y^2

    Градиент:
        df/dx = x
        df/dy = 20 * y
    """

    name = "QuadraticBowl"

    def __init__(self) -> None:
        self.x_star = np.array([0.0, 0.0], dtype=float)
        self.f_star = 0.0
        self.bounds = ((-10.0, 10.0), (-10.0, 10.0))

    def __call__(self, x: Vector) -> float:
        x = np.asarray(x, dtype=float)
        return float(0.5 * x[0] ** 2 + 10.0 * x[1] ** 2)

    def grad(self, x: Vector) -> Vector:
        x = np.asarray(x, dtype=float)
        return np.array([x[0], 20.0 * x[1]], dtype=float)


class Rosenbrock(TestFunction):
    """
    Функция Розенброка:
        f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2

    Градиент:
        df/dx = -2 * (1 - x) - 400 * x * (y - x^2)
        df/dy = 200 * (y - x^2)
    """

    name = "Rosenbrock"

    def __init__(self) -> None:
        self.x_star = np.array([1.0, 1.0], dtype=float)
        self.f_star = 0.0
        self.bounds = ((-3.0, 3.0), (-2.0, 4.0))

    def __call__(self, x: Vector) -> float:
        x = np.asarray(x, dtype=float)
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

    def grad(self, x: Vector) -> Vector:
        x = np.asarray(x, dtype=float)
        gx = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2)
        gy = 200.0 * (x[1] - x[0] ** 2)
        return np.array([gx, gy], dtype=float)


class Rastrigin(TestFunction):
    """
    Многоэкстремальная функция Растригина:
        f(x, y) = 20 + x^2 - 10*cos(2*pi*x) + y^2 - 10*cos(2*pi*y)

    Градиент:
        df/dx = 2*x + 20*pi*sin(2*pi*x)
        df/dy = 2*y + 20*pi*sin(2*pi*y)
    """

    name = "Rastrigin"

    def __init__(self) -> None:
        self.x_star = np.array([0.0, 0.0], dtype=float)
        self.f_star = 0.0
        self.bounds = ((-5.12, 5.12), (-5.12, 5.12))

    def __call__(self, x: Vector) -> float:
        x = np.asarray(x, dtype=float)
        return float(
            20.0
            + x[0] ** 2
            - 10.0 * np.cos(2.0 * np.pi * x[0])
            + x[1] ** 2
            - 10.0 * np.cos(2.0 * np.pi * x[1])
        )

    def grad(self, x: Vector) -> Vector:
        x = np.asarray(x, dtype=float)
        gx = 2.0 * x[0] + 20.0 * np.pi * np.sin(2.0 * np.pi * x[0])
        gy = 2.0 * x[1] + 20.0 * np.pi * np.sin(2.0 * np.pi * x[1])
        return np.array([gx, gy], dtype=float)


# =============================================================================
# 2. Оптимизаторы на NumPy
# =============================================================================


@dataclass
class OptimizerResult:
    """Результат работы оптимизатора."""

    name: str
    history: Trajectory
    loss_history: LossHistory
    n_iter: int
    converged: bool


class NumPyOptimizer:
    """Базовый класс оптимизатора на NumPy."""

    name = "NumPyOptimizer"

    def __init__(
        self,
        lr: float = 1e-2,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol

    def optimize(self, func: TestFunction, x0: Vector) -> OptimizerResult:
        raise NotImplementedError


class GradientDescent(NumPyOptimizer):
    """
    Классический градиентный спуск:
        w_{t+1} = w_t - eta * grad L(w_t)
    """

    name = "GD"

    def optimize(self, func: TestFunction, x0: Vector) -> OptimizerResult:
        x = np.asarray(x0, dtype=float).copy()
        history: Trajectory = [x.copy()]
        loss_history: LossHistory = [float(func(x))]
        converged = False

        for _ in range(self.max_iter):
            grad = func.grad(x)
            if np.linalg.norm(grad) < self.tol:
                converged = True
                break

            x = x - self.lr * grad
            value = float(func(x))

            if not np.isfinite(value):
                break

            history.append(x.copy())
            loss_history.append(value)

            if np.linalg.norm(func.grad(x)) < self.tol:
                converged = True
                break

        return OptimizerResult(
            name=self.name,
            history=history,
            loss_history=loss_history,
            n_iter=len(history) - 1,
            converged=converged,
        )


class SGDMomentum(NumPyOptimizer):
    """
    SGD с моментом Нестерова:
        v_{t+1} = beta * v_t + eta * grad f(x_t - beta * v_t)
        x_{t+1} = x_t - v_{t+1}
    """

    name = "SGD+Momentum"

    def __init__(
        self,
        lr: float = 1e-2,
        beta: float = 0.9,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        super().__init__(lr=lr, max_iter=max_iter, tol=tol)
        self.beta = beta

    def optimize(self, func: TestFunction, x0: Vector) -> OptimizerResult:
        x = np.asarray(x0, dtype=float).copy()
        velocity = np.zeros_like(x)

        history: Trajectory = [x.copy()]
        loss_history: LossHistory = [float(func(x))]
        converged = False

        for _ in range(self.max_iter):
            lookahead = x - self.beta * velocity
            grad = func.grad(lookahead)

            if np.linalg.norm(grad) < self.tol:
                converged = True
                break

            velocity = self.beta * velocity + self.lr * grad
            x = x - velocity
            value = float(func(x))

            if not np.isfinite(value):
                break

            history.append(x.copy())
            loss_history.append(value)

            if np.linalg.norm(func.grad(x)) < self.tol:
                converged = True
                break

        return OptimizerResult(
            name=self.name,
            history=history,
            loss_history=loss_history,
            n_iter=len(history) - 1,
            converged=converged,
        )


class AdamOptimizer(NumPyOptimizer):
    """
    Adam:
        m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        w_{t+1} = w_t - eta * m_hat / (sqrt(v_hat) + eps)
    """

    name = "Adam"

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        max_iter: int = 1000,
        tol: float = 1e-6,
    ) -> None:
        super().__init__(lr=lr, max_iter=max_iter, tol=tol)
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps

    def optimize(self, func: TestFunction, x0: Vector) -> OptimizerResult:
        x = np.asarray(x0, dtype=float).copy()
        m = np.zeros_like(x)
        v = np.zeros_like(x)

        history: Trajectory = [x.copy()]
        loss_history: LossHistory = [float(func(x))]
        converged = False

        for t in range(1, self.max_iter + 1):
            grad = func.grad(x)

            if np.linalg.norm(grad) < self.tol:
                converged = True
                break

            m = self.beta1 * m + (1.0 - self.beta1) * grad
            v = self.beta2 * v + (1.0 - self.beta2) * grad ** 2

            m_hat = m / (1.0 - self.beta1 ** t)
            v_hat = v / (1.0 - self.beta2 ** t)

            x = x - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            value = float(func(x))

            if not np.isfinite(value):
                break

            history.append(x.copy())
            loss_history.append(value)

            if np.linalg.norm(func.grad(x)) < self.tol:
                converged = True
                break

        return OptimizerResult(
            name=self.name,
            history=history,
            loss_history=loss_history,
            n_iter=len(history) - 1,
            converged=converged,
        )


class GeneticAlgorithm:
    """
    Генетический алгоритм с вещественным кодированием.

    Используются:
    - турнирная селекция;
    - арифметический кроссовер;
    - гауссова мутация;
    - элитизм.
    """

    name = "GA"

    def __init__(
        self,
        pop_size: int = 80,
        generations: int = 200,
        crossover_prob: float = 0.8,
        mutation_prob: float = 0.3,
        mutation_scale: float = 0.2,
        tournament_size: int = 3,
        elitism: int = 2,
        bounds: Optional[Sequence[Tuple[float, float]]] = None,
        tol: float = 1e-6,
        seed: int = 0,
    ) -> None:
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.mutation_scale = mutation_scale
        self.tournament_size = tournament_size
        self.elitism = elitism
        self.bounds = bounds
        self.tol = tol
        self.rng = np.random.default_rng(seed)

    def _tournament(
        self,
        population: NDArray[np.float64],
        values: NDArray[np.float64],
    ) -> Vector:
        idx = self.rng.integers(0, len(population), size=self.tournament_size)
        best = idx[np.argmin(values[idx])]
        return population[best].copy()

    def optimize(self, func: TestFunction, x0: Optional[Vector] = None) -> OptimizerResult:
        if self.bounds is not None:
            bounds = list(self.bounds)
        elif x0 is not None:
            x0 = np.asarray(x0, dtype=float)
            bounds = [(x0[i] - 5.0, x0[i] + 5.0) for i in range(len(x0))]
        else:
            raise ValueError("Нужно задать bounds или x0.")

        dim = len(bounds)
        low = np.array([b[0] for b in bounds], dtype=float)
        high = np.array([b[1] for b in bounds], dtype=float)

        population = self.rng.uniform(low, high, size=(self.pop_size, dim))

        history: Trajectory = []
        loss_history: LossHistory = []
        converged = False

        for generation in range(self.generations + 1):
            values = np.array([float(func(ind)) for ind in population])
            best_idx = int(np.argmin(values))
            best_value = float(values[best_idx])

            history.append(population[best_idx].copy())
            loss_history.append(best_value)

            if abs(best_value - func.f_star) < self.tol:
                converged = True
                break

            if generation == self.generations:
                break

            elite_idx = np.argsort(values)[: self.elitism]
            new_population: List[Vector] = [population[i].copy() for i in elite_idx]

            while len(new_population) < self.pop_size:
                parent1 = self._tournament(population, values)
                parent2 = self._tournament(population, values)

                if self.rng.random() < self.crossover_prob:
                    alpha = self.rng.random(dim)
                    child = alpha * parent1 + (1.0 - alpha) * parent2
                else:
                    child = parent1

                mask = self.rng.random(dim) < self.mutation_prob
                if np.any(mask):
                    scale = self.mutation_scale * (high[mask] - low[mask])
                    child[mask] += self.rng.normal(0.0, scale)

                child = np.clip(child, low, high)
                new_population.append(child)

            population = np.array(new_population)

        return OptimizerResult(
            name=self.name,
            history=history,
            loss_history=loss_history,
            n_iter=max(0, len(history) - 1),
            converged=converged,
        )


class LBFGSOptimizer:
    """Обёртка квазиньютоновского L-BFGS-B из scipy.optimize."""

    name = "L-BFGS"

    def __init__(self, max_iter: int = 500, tol: float = 1e-8) -> None:
        self.max_iter = max_iter
        self.tol = tol

    def optimize(self, func: TestFunction, x0: Vector) -> OptimizerResult:
        history: Trajectory = [np.asarray(x0, dtype=float).copy()]

        def callback(xk: NDArray[np.float64]) -> None:
            history.append(np.asarray(xk, dtype=float).copy())

        result = minimize(
            fun=lambda x: float(func(np.asarray(x, dtype=float))),
            x0=np.asarray(x0, dtype=float),
            jac=lambda x: func.grad(np.asarray(x, dtype=float)),
            method="L-BFGS-B",
            callback=callback,
            options={
                "maxiter": self.max_iter,
                "gtol": self.tol,
                "ftol": 1e-12,
            },
        )

        final_x = np.asarray(result.x, dtype=float)
        if not np.allclose(history[-1], final_x):
            history.append(final_x.copy())

        loss_history = [float(func(x)) for x in history]

        return OptimizerResult(
            name=self.name,
            history=history,
            loss_history=loss_history,
            n_iter=int(result.nit),
            converged=bool(result.success),
        )


# =============================================================================
# 3. Визуализация синтетических экспериментов
# =============================================================================


def ensure_output_dir() -> Path:
    # Папка результатов рядом с самим файлом скрипта,
    # независимо от текущей рабочей директории.
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir / "optimization_results"
    output_dir.mkdir(exist_ok=True)
    return output_dir


def plot_trajectories(
    func: TestFunction,
    optimizers: Sequence[Any],
    x0: Vector,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    title: str,
    save_path: Path,
) -> None:
    """Строит линии уровня функции и траектории оптимизаторов."""
    x_grid = np.linspace(xlim[0], xlim[1], 400)
    y_grid = np.linspace(ylim[0], ylim[1], 400)
    X, Y = np.meshgrid(x_grid, y_grid)

    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = func(np.array([X[i, j], Y[i, j]], dtype=float))

    fig, ax = plt.subplots(figsize=(8, 6))

    positive = Z[Z > 0]
    if positive.size > 0:
        levels = np.geomspace(
            max(float(positive.min()), 1e-6),
            float(np.percentile(positive, 95)),
            35,
        )
    else:
        levels = 25

    ax.contour(X, Y, Z, levels=levels, cmap="viridis", alpha=0.75)

    for optimizer in optimizers:
        result = optimizer.optimize(func, x0)
        trajectory = np.array(result.history, dtype=float)

        if trajectory.size == 0:
            continue

       # Проверяем: это GD и это график Rosenbrock?
        highlight_gd = (result.name == "GD") and (func.name == "Rosenbrock")
        
        ax.plot(
            trajectory[:, 0],
            trajectory[:, 1],
            linewidth=2.5 if highlight_gd else 1.7,
            linestyle="--" if highlight_gd else "-",
            zorder=10 if highlight_gd else 2,
            alpha=0.6 if highlight_gd else 0.9,
            label=f"{result.name} ({result.n_iter})",
        )
        ax.scatter(
            trajectory[0, 0],
            trajectory[0, 1],
            marker="o",
            s=35,
            edgecolor="black",
            zorder=5,  # <--- ВЫНОСИМ НА ПЕРЕДНИЙ ПЛАН
        )
        ax.scatter(
            trajectory[-1, 0],
            trajectory[-1, 1],
            marker="x",
            s=55,
            c="black",
            zorder=10, # <--- ВЫНОСИМ НА САМЫЙ ПЕРЕДНИЙ ПЛАН
        )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    # --- ДОБАВЛЯЕМ УСЛОВНЫЕ ОБОЗНАЧЕНИЯ ---
    from matplotlib.lines import Line2D
    # Создаем невидимые объекты-маркеры для легенды
    start_marker = Line2D([0], [0], marker='o', color='w', label='Старт', 
                          markerfacecolor='tab:red', markeredgecolor='black', markersize=8)
    end_marker = Line2D([0], [0], marker='x', color='black', label='Финиш', 
                        markeredgewidth=2, markersize=8)
    
    # Получаем текущие элементы легенды (линии) и добавляем к ним маркеры
    handles, labels = ax.get_legend_handles_labels()
    handles.extend([start_marker, end_marker])
    
    ax.legend(handles=handles, loc='best')

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def plot_convergence(
    func: TestFunction,
    optimizers: Sequence[Any],
    x0: Vector,
    title: str,
    save_path: Path,
) -> None:
    """Строит кривые сходимости log(f(w) - f*) от номера итерации."""
    fig, ax = plt.subplots(figsize=(8, 6))

    for optimizer in optimizers:
        result = optimizer.optimize(func, x0)
        losses = np.asarray(result.loss_history, dtype=float) - func.f_star
        losses = np.maximum(losses, 1e-16)
        ax.semilogy(
            np.arange(losses.size),
            losses,
            linewidth=1.7,
            label=result.name,
        )

    ax.set_xlabel("Итерация / поколение")
    ax.set_ylabel("log(f(w) - f*)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def rastrigin_stability_experiment(
    n_starts: int = 100,
    seed: int = 42,
    save_path: Optional[Path] = None,
) -> Tuple[float, float]:
    """
    Проверяет долю успешных запусков Adam и GA на Rastrigin
    из n_starts случайных начальных точек.
    """
    rng = np.random.default_rng(seed)
    func = Rastrigin()

    adam = AdamOptimizer(lr=0.01, max_iter=1500, tol=1e-7)
    ga = GeneticAlgorithm(
        pop_size=60,
        generations=150,
        mutation_scale=0.2,
        bounds=func.bounds,
        seed=seed,
    )

    adam_success = 0
    ga_success = 0
    threshold = 0.5

    for _ in range(n_starts):
        x0 = rng.uniform(-5.12, 5.12, size=2)

        result_adam = adam.optimize(func, x0)
        if result_adam.loss_history[-1] - func.f_star < threshold:
            adam_success += 1

        result_ga = ga.optimize(func, x0=x0)
        if result_ga.loss_history[-1] - func.f_star < threshold:
            ga_success += 1

    adam_rate = 100.0 * adam_success / n_starts
    ga_rate = 100.0 * ga_success / n_starts

    if save_path is not None:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(["Adam", "GA"], [adam_rate, ga_rate], color=["tab:blue", "tab:orange"])
        ax.set_ylabel("Доля успешных запусков, %")
        ax.set_title("Rastrigin: попадание в глобальный минимум")
        ax.set_ylim(0, 115)
        ax.grid(True, axis="y", alpha=0.3)

        for i, value in enumerate([adam_rate, ga_rate]):
            ax.text(i, value + 1.0, f"{value:.1f}%", ha="center")

        fig.tight_layout()
        fig.savefig(save_path, dpi=160)
        plt.close(fig)

    return adam_rate, ga_rate

def plot_lr_sensitivity(save_path: Path) -> None:
    """
    Эксперимент 1: Чувствительность к скорости обучения (Learning Rate).
    Демонстрирует расходимость GD при превышении условия устойчивости
    и стабильность Adam благодаря адаптивному шагу.
    """
    func = QuadraticBowl()
    x0 = np.array([2.0, 1.0], dtype=float)
    lrs = [1e-4, 1e-3, 1e-2, 1e-1, 0.25]  # Сетка из задания
    iterations = 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- График для GD ---
    for lr in lrs:
        opt = GradientDescent(lr=lr, max_iter=iterations)
        res = opt.optimize(func, x0)
        losses = np.asarray(res.loss_history)
        losses = np.maximum(losses, 1e-16)  # Защита от log(0)
        
        # Если расходимость, логарифм улетит в бесконечность, 
        # поэтому ограничим график по Y для красоты
        axes[0].semilogy(np.arange(losses.size), losses, label=f"lr={lr}")

    axes[0].set_title("GD: Чувствительность к Learning Rate")
    axes[0].set_xlabel("Итерация")
    axes[0].set_ylabel("log(f(w) - f*)")
    axes[0].set_ylim(1e-8, 1e5)  # Ограничиваем, чтобы увидеть расходимость
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    # --- График для Adam ---
    for lr in lrs:
        opt = AdamOptimizer(lr=lr, max_iter=iterations)
        res = opt.optimize(func, x0)
        losses = np.asarray(res.loss_history)
        losses = np.maximum(losses, 1e-16)
        
        axes[1].semilogy(np.arange(losses.size), losses, label=f"lr={lr}")

    axes[1].set_title("Adam: Чувствительность к Learning Rate")
    axes[1].set_xlabel("Итерация")
    axes[1].set_ylabel("log(f(w) - f*)")
    axes[1].legend()
    axes[1].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
# =============================================================================
# 4. ML-задача на PyTorch
# =============================================================================


class MLP(nn.Module):
    """Двухслойный персептрон для бинарной классификации."""

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 32,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_ml_tensors(
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Создаёт датасет make_moons и возвращает train/test тензоры."""
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=seed,
        stratify=y,
    )

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)

    return (
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )


def evaluate_torch_model(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
) -> Tuple[float, float]:
    """Возвращает loss и accuracy на выборке."""
    model.eval()
    with torch.no_grad():
        logits = model(X).squeeze(-1)
        loss = float(criterion(logits, y).item())
        predictions = (torch.sigmoid(logits) >= 0.5).float()
        accuracy = float((predictions == y).float().mean().item())
    return loss, accuracy


def train_torch_classifier(
    optimizer_name: str,
    epochs: int = 150,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Обучает MLP с выбранным оптимизатором и возвращает историю."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train, y_train, X_test, y_test = make_ml_tensors(seed=seed)
    model = MLP(input_dim=2, hidden_dim=32, output_dim=1)
    criterion = nn.BCEWithLogitsLoss()

    if optimizer_name == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    elif optimizer_name == "SGD+Momentum":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=weight_decay,
        )
    elif optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
    elif optimizer_name == "LBFGS":
        optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=20,
            history_size=10,
            line_search_fn="strong_wolfe",
        )
    else:
        raise ValueError(f"Неизвестный оптимизатор: {optimizer_name}")

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
    }

    for _ in range(epochs):
        model.train()

        if optimizer_name == "LBFGS":
            def closure() -> torch.Tensor:
                optimizer.zero_grad()
                logits = model(X_train).squeeze(-1)
                loss = criterion(logits, y_train)

                # L2-регуляризация вручную для LBFGS.
                l2 = sum((parameter ** 2).sum() for parameter in model.parameters())
                loss = loss + 0.5 * weight_decay * l2

                loss.backward()
                return loss

            optimizer.step(closure)
        else:
            optimizer.zero_grad()
            logits = model(X_train).squeeze(-1)
            loss = criterion(logits, y_train)
            loss.backward()
            optimizer.step()

        train_loss, train_acc = evaluate_torch_model(
            model,
            X_train,
            y_train,
            criterion,
        )
        test_loss, test_acc = evaluate_torch_model(
            model,
            X_test,
            y_test,
            criterion,
        )

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

    return history


def plot_ml_results(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: Path,
) -> None:
    """Строит графики Train/Test Loss и Train/Test Accuracy по эпохам."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    for name, history in histories.items():
        axes[0].plot(
            history["train_loss"],
            linestyle="--",
            label=f"{name} train",
        )
        axes[0].plot(
            history["test_loss"],
            linestyle="-",
            label=f"{name} test",
        )

        axes[1].plot(
            history["train_acc"],
            linestyle="--",
            label=f"{name} train",
        )
        axes[1].plot(
            history["test_acc"],
            linestyle="-",
            label=f"{name} test",
        )

    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_xlabel("Эпоха")

    axes[0].set_title("MLP на make_moons: Loss")
    axes[1].set_title("MLP на make_moons: Accuracy")

    axes[0].grid(True, alpha=0.3)
    axes[1].grid(True, alpha=0.3)

    axes[0].legend(ncol=2, fontsize=8)
    axes[1].legend(ncol=2, fontsize=8)

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


# =============================================================================
# 5. Основной сценарий экспериментов
# =============================================================================


def main() -> None:
    output_dir = ensure_output_dir()

    # -------------------------------------------------------------------------
    # Эксперимент 1. QuadraticBowl: траектории и сходимость.
    # -------------------------------------------------------------------------
    quadratic = QuadraticBowl()
    x0_quadratic = np.array([2.0, 1.0], dtype=float)

    quadratic_optimizers = [
        GradientDescent(lr=0.1, max_iter=200),
        SGDMomentum(lr=0.05, beta=0.9, max_iter=200),
        AdamOptimizer(lr=0.1, max_iter=200),
        LBFGSOptimizer(max_iter=200),
    ]

    plot_trajectories(
        func=quadratic,
        optimizers=quadratic_optimizers,
        x0=x0_quadratic,
        xlim=(-3.0, 3.0),
        ylim=(-2.0, 2.0),
        title="QuadraticBowl: траектории оптимизаторов",
        save_path=output_dir / "quadratic_trajectories.png",
    )

    plot_convergence(
        func=quadratic,
        optimizers=quadratic_optimizers,
        x0=x0_quadratic,
        title="QuadraticBowl: кривые сходимости",
        save_path=output_dir / "quadratic_convergence.png",
    )

    # --- ДОБАВЛЯЕМ НОВЫЙ ВЫЗОВ ---
    plot_lr_sensitivity(
        save_path=output_dir / "lr_sensitivity.png"
    )
    # ------------------------------

    # -------------------------------------------------------------------------
    # Эксперимент 2. Rosenbrock: траектории и сходимость.
    # -------------------------------------------------------------------------
    rosenbrock = Rosenbrock()
    x0_rosenbrock = np.array([-1.2, 1.0], dtype=float)

    rosenbrock_optimizers = [
        GradientDescent(lr=0.0005, max_iter=5000),
        SGDMomentum(lr=0.0005, beta=0.9, max_iter=5000),
        AdamOptimizer(lr=0.01, max_iter=5000),
        LBFGSOptimizer(max_iter=500),
    ]

    plot_trajectories(
        func=rosenbrock,
        optimizers=rosenbrock_optimizers,
        x0=x0_rosenbrock,
        xlim=(-2.0, 2.0),
        ylim=(-1.0, 3.0),
        title="Rosenbrock: траектории оптимизаторов",
        save_path=output_dir / "rosenbrock_trajectories.png",
    )

    plot_convergence(
        func=rosenbrock,
        optimizers=rosenbrock_optimizers,
        x0=x0_rosenbrock,
        title="Rosenbrock: кривые сходимости",
        save_path=output_dir / "rosenbrock_convergence.png",
    )

    # -------------------------------------------------------------------------
    # Эксперимент 3. Rastrigin: Adam vs GA, 100 случайных стартов.
    # -------------------------------------------------------------------------
    adam_rate, ga_rate = rastrigin_stability_experiment(
        n_starts=100,
        seed=42,
        save_path=output_dir / "rastrigin_stability.png",
    )

    print("Rastrigin: доля попаданий в глобальный минимум")
    print(f"  Adam: {adam_rate:.1f}%")
    print(f"  GA:   {ga_rate:.1f}%")

    # -------------------------------------------------------------------------
    # Эксперимент 4. MLP на make_moons: сравнение torch-оптимизаторов.
    # -------------------------------------------------------------------------
    ml_histories: Dict[str, Dict[str, List[float]]] = {}

    torch_experiments = [
        ("SGD", 0.05),
        ("SGD+Momentum", 0.05),
        ("Adam", 0.01),
        ("LBFGS", 1.0),
    ]

    for optimizer_name, learning_rate in torch_experiments:
        print(f"Обучение MLP с оптимизатором {optimizer_name}...")
        ml_histories[optimizer_name] = train_torch_classifier(
            optimizer_name=optimizer_name,
            epochs=150,
            lr=learning_rate,
            weight_decay=1e-4,
            seed=42,
        )

    plot_ml_results(
        histories=ml_histories,
        save_path=output_dir / "ml_training_curves.png",
    )

    print(f"Готово. Графики сохранены в папку: {output_dir.resolve()}")


if __name__ == "__main__":
    main()