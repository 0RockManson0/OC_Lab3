#!/usr/bin/env python3
# Лабораторная работа № 3. Виртуальная память
# Опыт 1: anonymous mmap; Опыт 2: NumPy, обход матрицы по строкам/столбцам.

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


RESULTS_FILE = Path("lab3_results.json")
BLOCK_SIZE = 256 << 20       # 256 МиБ
DEFAULT_N = 8192             # 8192 * 8192 * 4 = 256 МиБ


def linux_status():
    """Возвращает VmSize и VmRSS процесса в МиБ."""
    values = {}
    with open("/proc/self/status", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith(("VmSize:", "VmRSS:")):
                key, value, unit = line.split()[:3]
                values[key.rstrip(":")] = int(value) / 1024.0
    return values


def minor_faults():
    """Поле minflt из /proc/self/stat (после последней ')' в имени процесса)."""
    text = Path("/proc/self/stat").read_text(encoding="utf-8")
    tail = text[text.rfind(")") + 1:].split()
    return int(tail[7])


def snapshot(label, previous_faults=None):
    mem = linux_status()
    faults = minor_faults()
    delta = None if previous_faults is None else faults - previous_faults
    print(
        f"{label}: VmSize={mem.get('VmSize', 0):.2f} МиБ; "
        f"VmRSS={mem.get('VmRSS', 0):.2f} МиБ; "
        f"minor_faults={faults}; прирост={delta if delta is not None else '—'}"
    )
    return {
        "stage": label,
        "vmsize_mib": round(mem.get("VmSize", 0), 3),
        "rss_mib": round(mem.get("VmRSS", 0), 3),
        "minor_faults": faults,
        "minor_faults_delta": delta,
    }


def get_page_size():
    return os.sysconf("SC_PAGE_SIZE")


def experiment1():
    print("\n" + "=" * 68)
    print("ОПЫТ 1. «Выделить — не значит получить»")
    print("=" * 68)

    page_size = get_page_size()
    print(f"Размер страницы: {page_size} байт ({page_size / 1024:.1f} КиБ)")
    print(f"Размер блока: {BLOCK_SIZE} байт ({BLOCK_SIZE / (1 << 20):.0f} МиБ)")
    print(f"Число страниц базового размера: {BLOCK_SIZE // page_size}")

    rows = []
    prev = None
    rows.append(snapshot("Начало", prev))
    prev = rows[-1]["minor_faults"]

    # Анонимное отображение: содержимое не трогаем до следующего этапа.
    import mmap
    block = mmap.mmap(-1, BLOCK_SIZE, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                      prot=mmap.PROT_READ | mmap.PROT_WRITE)
    rows.append(snapshot("После выделения", prev))
    prev = rows[-1]["minor_faults"]

    # Первое чтение: по одному байту на каждую базовую страницу.
    checksum = 0
    start = time.perf_counter()
    for offset in range(0, BLOCK_SIZE, page_size):
        checksum += block[offset]
    read_ms = (time.perf_counter() - start) * 1000
    print(f"Контрольная сумма первого чтения: {checksum}")
    rows.append(snapshot("После первого чтения", prev))
    rows[-1]["time_ms"] = round(read_ms, 3)
    prev = rows[-1]["minor_faults"]

    # Первая запись.
    start = time.perf_counter()
    for offset in range(0, BLOCK_SIZE, page_size):
        block[offset] = 1
    write1_ms = (time.perf_counter() - start) * 1000
    rows.append(snapshot("После первой записи", prev))
    rows[-1]["time_ms"] = round(write1_ms, 3)
    prev = rows[-1]["minor_faults"]

    # Повторная запись.
    start = time.perf_counter()
    for offset in range(0, BLOCK_SIZE, page_size):
        block[offset] = 2
    write2_ms = (time.perf_counter() - start) * 1000
    rows.append(snapshot("После повторной записи", prev))
    rows[-1]["time_ms"] = round(write2_ms, 3)

    # Проверяем несколько реально записанных байтов.
    positions = [0, page_size, 2 * page_size, BLOCK_SIZE - page_size]
    checks = {str(pos): block[pos] for pos in positions}
    print("Проверка записанных позиций:", checks)
    if any(value != 2 for value in checks.values()):
        raise RuntimeError("Проверка повторной записи не пройдена")

    block.close()
    rows.append(snapshot("После освобождения", None))
    print(f"Время первого чтения: {read_ms:.3f} мс")
    print(f"Время первой записи: {write1_ms:.3f} мс")
    print(f"Время повторной записи: {write2_ms:.3f} мс")

    return {
        "page_size": page_size,
        "block_size": BLOCK_SIZE,
        "pages": BLOCK_SIZE // page_size,
        "checksum": checksum,
        "read_ms": round(read_ms, 3),
        "write1_ms": round(write1_ms, 3),
        "write2_ms": round(write2_ms, 3),
        "write_verification": checks,
        "rows": rows,
        "method": "Анонимное отображение mmap, MAP_PRIVATE | MAP_ANONYMOUS",
    }


def experiment2(n):
    print("\n" + "=" * 68)
    print("ОПЫТ 2. «Матрица по строкам и по столбцам»")
    print("=" * 68)

    required = n * n * np.dtype(np.int32).itemsize
    print(f"N={n}; размер массива={required / (1 << 20):.2f} МиБ")
    print("Создание и заполнение одномерного массива int32...")
    a = np.arange(n * n, dtype=np.int32)

    # Суммирование в int64 предотвращает переполнение суммы int32.
    def by_rows():
        total = 0
        for i in range(n):
            start = i * n
            total += int(np.sum(a[start:start + n], dtype=np.int64))
        return total

    def by_columns():
        total = 0
        for j in range(n):
            total += int(np.sum(a[j::n], dtype=np.int64))
        return total

    # Три измерения каждого способа. Создание массива не входит во время.
    row_times, col_times = [], []
    row_sum = col_sum = None

    for run in range(1, 4):
        t0 = time.perf_counter()
        row_sum = by_rows()
        row_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        col_sum = by_columns()
        col_times.append((time.perf_counter() - t0) * 1000)

        print(f"Повтор {run}: строки={row_times[-1]:.3f} мс; "
              f"столбцы={col_times[-1]:.3f} мс")

    if row_sum != col_sum:
        raise RuntimeError(f"Суммы не совпали: {row_sum} != {col_sum}")

    row_avg = sum(row_times) / len(row_times)
    col_avg = sum(col_times) / len(col_times)
    ratio = col_avg / row_avg if row_avg else float("inf")

    print(f"Сумма по строкам: {row_sum}")
    print(f"Сумма по столбцам: {col_sum}")
    print(f"Среднее по строкам: {row_avg:.3f} мс")
    print(f"Среднее по столбцам: {col_avg:.3f} мс")
    print(f"Столбцы медленнее в: {ratio:.2f} раза")

    return {
        "n": n,
        "array_bytes": required,
        "row_sum": row_sum,
        "column_sum": col_sum,
        "row_times_ms": [round(x, 3) for x in row_times],
        "column_times_ms": [round(x, 3) for x in col_times],
        "row_average_ms": round(row_avg, 3),
        "column_average_ms": round(col_avg, 3),
        "column_slower_ratio": round(ratio, 3),
        "page_size": get_page_size(),
    }


def environment():
    def command(args):
        try:
            return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
        except Exception as exc:
            return f"Не удалось выполнить: {exc}"

    return {
        "os": platform.platform(),
        "kernel": command(["uname", "-r"]),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "ram": command(["free", "-h"]),
        "page_size": get_page_size(),
        "cpu": platform.processor() or command(["bash", "-lc", "lscpu | grep 'Model name' | head -1"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Лабораторная работа №3")
    parser.add_argument("--only", choices=["all", "1", "2"], default="all",
                        help="Какой опыт запускать (по умолчанию оба)")
    parser.add_argument("--n", type=int, default=DEFAULT_N,
                        help="Размер матрицы N (8192 или 4096 при нехватке памяти)")
    args = parser.parse_args()

    if sys.platform != "linux":
        print("ОШИБКА: лабораторная должна выполняться в Linux/WSL2.")
        sys.exit(1)
    if args.n not in (4096, 8192):
        print("Предупреждение: в задании рекомендованы N=8192 или N=4096.")

    print("СРЕДА ВЫПОЛНЕНИЯ")
    env = environment()
    for key, value in env.items():
        print(f"{key}: {value}")

    result = {"environment": env}
    if args.only in ("all", "1"):
        result["experiment1"] = experiment1()
    if args.only in ("all", "2"):
        result["experiment2"] = experiment2(args.n)

    RESULTS_FILE.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nРезультаты сохранены в файл: {RESULTS_FILE.resolve()}")


if __name__ == "__main__":
    main()
