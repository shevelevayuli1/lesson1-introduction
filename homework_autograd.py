"""Задание 2: Автоматическое дифференцирование (autograd) в PyTorch."""
from __future__ import annotations

import torch

def simple_gradients() -> dict[str, torch.Tensor]:
    """2.1 Вычисляет f(x, y, z) = x^2 + y^2 + z^2 + 2*x*y*z и сравнивает с аналитикой"""
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(3.0, requires_grad=True)
    z = torch.tensor(4.0, requires_grad=True)

    f = x**2 + y**2 + z**2 + 2.0 * x * y * z
    f.backward()

    # df/dx = 2*x + 2*y*z
    # df/dy = 2*y + 2*x*z
    # df/dz = 2*z + 2*x*y
    grad_x_analytical = 2.0 * x.detach() + 2.0 * y.detach() * z.detach()
    grad_y_analytical = 2.0 * y.detach() + 2.0 * x.detach() * z.detach()
    grad_z_analytical = 2.0 * z.detach() + 2.0 * x.detach() * y.detach()

    assert torch.allclose(x.grad, grad_x_analytical)
    assert torch.allclose(y.grad, grad_y_analytical)
    assert torch.allclose(z.grad, grad_z_analytical)

    return {
        "f": f.detach(),
        "grad_x": x.grad.detach(),
        "grad_y": y.grad.detach(),
        "grad_z": z.grad.detach(),
        "analytical_x": grad_x_analytical,
        "analytical_y": grad_y_analytical,
        "analytical_z": grad_z_analytical,
    }

def mse_loss_gradients() -> dict[str, torch.Tensor]:
    """2.2 MSE для y_pred = w * x + b и градиенты по w и b"""
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    y_true = torch.tensor([3.0, 5.0, 7.0, 9.0], dtype=torch.float32)

    if x.shape != y_true.shape:
        raise ValueError("Размеры x и y_true должны совпадать.")

    w = torch.tensor(1.5, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(0.5, dtype=torch.float32, requires_grad=True)

    y_pred = w * x + b
    mse = torch.mean((y_pred - y_true) ** 2)
    mse.backward()

    # MSE = (1/n) * sum((w*x_i + b - y_i)^2):
    # d(MSE)/dw = (2/n) * sum((y_pred - y_true) * x)
    # d(MSE)/db = (2/n) * sum(y_pred - y_true)
    diff = (y_pred.detach() - y_true)
    n = float(x.numel())
    grad_w_analytical = (2.0 / n) * torch.sum(diff * x)
    grad_b_analytical = (2.0 / n) * torch.sum(diff)

    assert torch.allclose(w.grad, grad_w_analytical, atol=1e-5)
    assert torch.allclose(b.grad, grad_b_analytical, atol=1e-5)

    return {
        "mse": mse.detach(),
        "grad_w": w.grad.detach(),
        "grad_b": b.grad.detach(),
    }

def chain_rule_check() -> dict[str, torch.Tensor]:
    """2.3 Градиент f(x) = sin(x^2 + 1) через backward() и torch.autograd.grad."""
    x_val = torch.tensor(1.2, dtype=torch.float32)

    # .backward()
    x_bwd = x_val.clone().detach().requires_grad_(True)
    f_bwd = torch.sin(x_bwd**2 + 1.0)
    f_bwd.backward()
    grad_bwd = x_bwd.grad.detach()

    # torch.autograd.grad
    x_ag = x_val.clone().detach().requires_grad_(True)
    f_ag = torch.sin(x_ag**2 + 1.0)
    (grad_ag,) = torch.autograd.grad(outputs=f_ag, inputs=x_ag)

    # d/dx sin(x^2 + 1) = cos(x^2 + 1) * 2x
    grad_analytical = torch.cos(x_val**2 + 1.0) * (2.0 * x_val)

    assert torch.allclose(grad_bwd, grad_ag, atol=1e-5)
    assert torch.allclose(grad_ag, grad_analytical, atol=1e-5)

    return {
        "f": f_ag.detach(),
        "grad_backward": grad_bwd,
        "grad_autograd": grad_ag.detach(),
        "grad_analytical": grad_analytical,
    }

def main() -> None:
    """Все проверки задания 2"""
    r1 = simple_gradients()
    print("=== 2.1 Простые вычисления с градиентами ===")
    print(f"f = {r1['f'].item():.4f}")
    print(
        f"autograd (dx, dy, dz) = ({r1['grad_x'].item():.4f}, "
        f"{r1['grad_y'].item():.4f}, {r1['grad_z'].item():.4f})"
    )
    print(
        f"аналитика (dx, dy, dz) = ({r1['analytical_x'].item():.4f}, "
        f"{r1['analytical_y'].item():.4f}, {r1['analytical_z'].item():.4f})"
    )

    r2 = mse_loss_gradients()
    print("\n=== 2.2 Градиент MSE ===")
    print(f"MSE = {r2['mse'].item():.4f}, grad_w = {r2['grad_w'].item():.4f}, grad_b = {r2['grad_b'].item():.4f}")

    r3 = chain_rule_check()
    print("\n=== 2.3 Цепное правило для f(x) = sin(x^2 + 1) ===")
    print(
        f"f = {r3['f'].item():.4f}, backward = {r3['grad_backward'].item():.4f}, "
        f"autograd.grad = {r3['grad_autograd'].item():.4f}, аналитика = {r3['grad_analytical'].item():.4f}"
    )

if __name__ == "__main__":
    main()


