"""Задание 1: Создание и манипуляции с тензорами в PyTorch."""
from __future__ import annotations

import torch

def create_tensors() -> dict[str, torch.Tensor]:
    """1.1 Базовые тензоры заданных размеров и типов"""
    torch.manual_seed(42)

    t_rand = torch.rand(3, 4)  # случайные числа в [0, 1) размером 3x4
    t_zeros = torch.zeros(2, 3, 4)  # нули размером 2x3x4
    t_ones = torch.ones(5, 5)  # единицы размером 5x5
    t_range_4x4 = torch.arange(16, dtype=torch.int64).reshape(4, 4)  # 0..15 -> 4x4

    return {
        "rand_3x4": t_rand,
        "zeros_2x3x4": t_zeros,
        "ones_5x5": t_ones,
        "arange_4x4": t_range_4x4,
    }

def tensor_operations() -> dict[str, torch.Tensor]:
    """1.2 Операции над тензорами A и B"""
    torch.manual_seed(42)

    A = torch.randn(3, 4)
    B = torch.randn(4, 3)

    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError("Некорректные размерности тензоров A и B для матричного умножения.")

    A_T = A.T  # транспонирование A -> (4, 3)
    matmul_AB = A @ B  # матричное умножение A и B -> (3, 3)
    elemwise_mul = A * B.T  # поэлементное умножение A (3x4) и B.T (3x4)
    sum_A = torch.sum(A)  # сумма всех элементов тензора A

    return {
        "A": A,
        "B": B,
        "A_T": A_T,
        "matmul_AB": matmul_AB,
        "elemwise_mul": elemwise_mul,
        "sum_A": sum_A,
    }

def indexing_and_slicing() -> dict[str, torch.Tensor]:
    """1.3 Индексация и срезы на тензоре 5x5"""
    tensor_5x5 = torch.arange(25, dtype=torch.int64).reshape(5, 5)

    first_row = tensor_5x5[0, :]  # первая строка
    last_col = tensor_5x5[:, -1]  # последний столбец
    center_2x2 = tensor_5x5[1:3, 1:3]  # подматрица 2x2 из центра (строки 1..2, столбцы 1..2)
    even_indices = tensor_5x5[::2, ::2]  # элементы с чётными индексами по строкам и столбцам

    return {
        "tensor_5x5": tensor_5x5,
        "first_row": first_row,
        "last_col": last_col,
        "center_2x2": center_2x2,
        "even_indices": even_indices,
    }

def reshape_experiments() -> dict[str, torch.Tensor]:
    """1.4 Тензор из 24 элементов делается в различные формы"""
    base = torch.arange(24, dtype=torch.int64)
    target_shapes = [
        (2, 12),
        (3, 8),
        (4, 6),
        (2, 3, 4),
        (2, 2, 2, 3),
    ]

    reshaped: dict[str, torch.Tensor] = {}
    for shape in target_shapes:
        if base.numel() != torch.tensor(shape).prod().item():
            raise ValueError(f"Число элементов не совпадает для формы {shape}")
        reshaped[str(shape)] = base.reshape(shape)

    return reshaped

def main() -> None:
    """Проверки и выводит краткие результаты задания 1"""
    t1 = create_tensors()
    print("=== 1.1 Создание тензоров ===")
    for k, v in t1.items():
        print(f"{k}: shape={tuple(v.shape)}, dtype={v.dtype}")

    t2 = tensor_operations()
    print("\n=== 1.2 Операции с тензорами ===")
    print("A.T shape:", tuple(t2["A_T"].shape))
    print("A @ B shape:", tuple(t2["matmul_AB"].shape))
    print("A * B.T shape:", tuple(t2["elemwise_mul"].shape))
    print("sum(A):", f"{t2['sum_A'].item():.4f}")

    t3 = indexing_and_slicing()
    print("\n=== 1.3 Индексация и срезы (5x5) ===")
    print("Первая строка:", t3["first_row"].tolist())
    print("Последний столбец:", t3["last_col"].tolist())
    print("Центр 2x2:\n", t3["center_2x2"])
    print("Чётные индексы [::2, ::2]:\n", t3["even_indices"])

    t4 = reshape_experiments()
    print("\n=== 1.4 Работа с формами (24 элемента) ===")
    for shape_str, tensor in t4.items():
        print(f"Форма {shape_str}: shape={tuple(tensor.shape)}")

if __name__ == "__main__":
    main()