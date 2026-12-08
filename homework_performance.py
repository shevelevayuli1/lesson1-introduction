"""Задание 3: Сравнение производительности CPU vs CUDA (GPU) в PyTorch."""
from __future__ import annotations

import time
from typing import Callable

import torch

def create_large_matrices() -> list[tuple[torch.Tensor, torch.Tensor]]:
    """3.1 Пары больших матриц для трёх наборов размеров"""
    torch.manual_seed(42)
    configs = [
        (64, 1024, 1024),
        (128, 512, 512),
        (256, 256, 256),
    ]
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch, rows, cols in configs:
        a = torch.randn(batch, rows, cols, dtype=torch.float32)
        b = torch.randn(batch, rows, cols, dtype=torch.float32)
        pairs.append((a, b))
    return pairs

def measure_cpu_time_ms(fn: Callable[[], object], warmup: int = 3, runs: int = 10) -> float:
    """3.2 Среднее время выполнения операции на CPU"""
    if runs <= 0:
        raise ValueError("Число замеров runs должно быть положительным.")
    for _ in range(warmup):
        fn()
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    end = time.perf_counter()
    return ((end - start) / runs) * 1000.0

def measure_gpu_time_ms(fn: Callable[[], object], warmup: int = 3, runs: int = 10) -> float | None:
    """3.2 Среднее время выполнения операции на GPU (torch.cuda.Event)"""
    if not torch.cuda.is_available():
        return None
    if runs <= 0:
        raise ValueError("Число замеров runs должно быть положительным.")

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(runs):
        fn()
    end_event.record()
    torch.cuda.synchronize()

    total_ms = start_event.elapsed_time(end_event)
    return float(total_ms / runs)

def build_operations(x: torch.Tensor, y: torch.Tensor) -> dict[str, Callable[[], object]]:
    """Словарь из 5 требуемых операций над тензорами"""
    return {
        "Матричное умножение": lambda: torch.matmul(x, y),
        "Поэлементное сложение": lambda: x + y,
        "Поэлементное умножение": lambda: x * y,
        "Транспонирование": lambda: x.transpose(-1, -2),
        "Сумма всех элементов": lambda: torch.sum(x),
    }

def benchmark_all() -> None:
    """3.3 Операции на CPU и GPU (если доступен) и таблица"""
    cuda_available = torch.cuda.is_available()
    print(f"CUDA доступен: {cuda_available}")

    pairs = create_large_matrices()
    for a_cpu, b_cpu in pairs:
        print(f"\n=== Размерность тензоров: {tuple(a_cpu.shape)} ===")
        print(f"{'Операция':<26} | {'CPU (мс)':>10} | {'GPU (мс)':>10} | {'Ускорение':>10}")
        print("-" * 66)

        cpu_ops = build_operations(a_cpu, b_cpu)
        if cuda_available:
            a_gpu = a_cpu.to("cuda", non_blocking=True)
            b_gpu = b_cpu.to("cuda", non_blocking=True)
            gpu_ops = build_operations(a_gpu, b_gpu)
        else:
            gpu_ops = {}

        for op_name, cpu_fn in cpu_ops.items():
            cpu_ms = measure_cpu_time_ms(cpu_fn)
            if cuda_available:
                gpu_ms = measure_gpu_time_ms(gpu_ops[op_name])
                assert gpu_ms is not None
                speedup = cpu_ms / gpu_ms if gpu_ms > 0 else float("inf")
                gpu_str = f"{gpu_ms:10.3f}"
                speedup_str = f"{speedup:9.2f}x"
            else:
                gpu_str = f"{'N/A':>10}"
                speedup_str = f"{'N/A':>10}"

            print(f"{op_name:<26} | {cpu_ms:10.3f} | {gpu_str} | {speedup_str}")

def print_analysis() -> None:
    """3.4 Краткий анализ результатов CPU vs GPU"""
    print("\n=== 3.4 Анализ результатов ===")
    print("1. Наибольшее ускорение на GPU обычно даёт матричное умножение (torch.matmul) на крупных тензорах.")
    print("2. Лёгкие операции (например, транспонирование или поэлементные операции на малых размерах) могут быть медленнее из-за накладных расходов на запуск ядер CUDA.")
    print("3. Рост размера матриц повышает долю параллельных вычислений и обычно увеличивает выигрыш GPU до насыщения ядер.")
    print("4. Передача данных CPU <-> GPU (Host <-> Device) идёт по шине PCIe и имеет заметную задержку, поэтому копировать данные нужно реже.")

def main() -> None:
    """Точка входа для запуска бенчмарка"""
    benchmark_all()
    print_analysis()

if __name__ == "__main__":
    main()