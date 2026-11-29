import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from typing import Tuple

class TestFunction:
    name: str = "TestFunction"
    bounds: Tuple[Tuple[float, float], ...]
    
    def __call__(self, x: np.ndarray) -> float:
        raise NotImplementedError
        
    def grad(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

class Rosenbrock(TestFunction):
    name = "Rosenbrock"
    
    def __init__(self) -> None:
        self.x_star = np.array([1.0, 1.0], dtype=float)
        self.f_star = 0.0
        self.bounds = ((-3.0, 3.0), (-2.0, 4.0))

    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=float)
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

    def grad(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        gx = -2.0 * (1.0 - x[0]) - 400.0 * x[0] * (x[1] - x[0] ** 2)
        gy = 200.0 * (x[1] - x[0] ** 2)
        return np.array([gx, gy], dtype=float)

def plot_gradient_verification(func: TestFunction, save_path: Path) -> None:
    rng = np.random.default_rng(42)
    n_points = 500
    eps = 1e-6

    low = np.array([b[0] for b in func.bounds])
    high = np.array([b[1] for b in func.bounds])
    points = rng.uniform(low, high, size=(n_points, len(func.bounds)))
    
    analytical_grads = []
    numerical_grads = []
    
    for p in points:
        grad_analytic = func.grad(p)
        analytical_grads.extend(grad_analytic)

        grad_numeric = np.zeros_like(p)
        for i in range(len(p)):
            p_plus = p.copy()
            p_minus = p.copy()
            p_plus[i] += eps
            p_minus[i] -= eps
            grad_numeric[i] = (func(p_plus) - func(p_minus)) / (2 * eps)
        numerical_grads.extend(grad_numeric)
        
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(numerical_grads, analytical_grads, alpha=0.5, s=10, color='tab:blue')
    
    min_val = min(min(numerical_grads), min(analytical_grads))
    max_val = max(max(numerical_grads), max(analytical_grads))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='y = x')
    
    ax.set_xlabel("Численный градиент")
    ax.set_ylabel("Аналитический градиент")
    ax.set_title(f"Верификация градиента: {func.name}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"✓ График верификации градиента сохранен: {save_path}")


class MLP(nn.Module):
    def __init__(self, input_dim: int = 2, hidden_dim: int = 32, output_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_ml_tensors(seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    X, y = make_moons(n_samples=1000, noise=0.25, random_state=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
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


def plot_mlp_decision_boundary(
    model: nn.Module, 
    X_train: torch.Tensor, 
    y_train: torch.Tensor,
    X_test: torch.Tensor, 
    y_test: torch.Tensor,
    save_path: Path
) -> None:

    model.eval()
    
    # Создаем сетку для контурного графика
    x_min, x_max = X_train[:, 0].min().item() - 0.5, X_train[:, 0].max().item() + 0.5
    y_min, y_max = X_train[:, 1].min().item() - 0.5, X_train[:, 1].max().item() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    grid_tensor = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    
    with torch.no_grad():
        logits = model(grid_tensor).squeeze(-1)
        probs = torch.sigmoid(logits).numpy()
        Z = probs.reshape(xx.shape)
        
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.contourf(xx, yy, Z, levels=20, cmap='RdBu', alpha=0.6)
    ax.contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=1.5) # Четкая граница 0.5
    
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap='RdBu', edgecolor='black', s=30, label='Train', alpha=0.8)
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap='RdBu', marker='x', s=20, label='Test', alpha=0.7)
    
    ax.set_xlabel("Признак 1 (стандартизированный)")
    ax.set_ylabel("Признак 2 (стандартизированный)")
    ax.set_title("Граница принятия решений MLP (Валидация обобщающей способности)")
    ax.legend(loc='upper right')
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f"✓ График границы решений MLP сохранен: {save_path}")

def main():
    output_dir = Path("validation_results")
    output_dir.mkdir(exist_ok=True)
    
    print("Запуск процедур валидации...\n")
    
    print("1. Вычисление и сравнение градиентов для функции Розенброка (500 точек)...")
    rosenbrock = Rosenbrock()
    plot_gradient_verification(rosenbrock, output_dir / "gradient_verification.png")
    
    print("\n2. Генерация данных make_moons и обучение эталонного MLP...")
    X_train, y_train, X_test, y_test = make_ml_tensors(seed=42)
    
    val_model = MLP(input_dim=2, hidden_dim=32, output_dim=1)
    optimizer = torch.optim.Adam(val_model.parameters(), lr=0.01, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(150):
        val_model.train()
        optimizer.zero_grad()
        logits = val_model(X_train).squeeze(-1)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        
    print("3. Построение контурного графика границы решений...")
    plot_mlp_decision_boundary(val_model, X_train, y_train, X_test, y_test, output_dir / "mlp_decision_boundary.png")
    
    print(f"\n✅ Готово! Все графики успешно сохранены в папку: {output_dir.resolve()}")
    print("Теперь вы можете вставить их в раздел 'ВЕРИФИКАЦИЯ И ВАЛИДАЦИЯ' вашего отчета.")

if __name__ == "__main__":
    main()
