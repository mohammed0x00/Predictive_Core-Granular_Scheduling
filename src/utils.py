from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=float), q))


def gamma_sample(rng: np.random.Generator, mean: float, cv: float, minimum: float = 1e-6) -> float:
    """Sample a positive duration with a configured mean and coefficient of variation."""

    if mean <= 0:
        return 0.0
    cv = max(cv, 1e-6)
    shape = 1.0 / (cv * cv)
    scale = mean / shape
    return max(float(rng.gamma(shape=shape, scale=scale)), minimum)


def poisson_quantile(mean: float, probability: float) -> int:
    """Small dependency-free Poisson quantile.

    The warm-pool controller uses this for short prediction windows. For very
    large means, a normal approximation keeps the loop cheap.
    """

    mean = max(0.0, float(mean))
    probability = min(max(probability, 0.0), 1.0)
    if mean == 0.0:
        return 0
    if mean > 100.0:
        z = 2.33 if probability >= 0.99 else 1.65
        return max(0, int(math.ceil(mean + z * math.sqrt(mean))))

    cumulative = 0.0
    probability_mass = math.exp(-mean)
    k = 0
    while cumulative < probability and k < 10000:
        cumulative += probability_mass
        if cumulative >= probability:
            return k
        k += 1
        probability_mass *= mean / k
    return k


def multiplicative_lognormal_noise(rng: np.random.Generator, value: float, std: float) -> float:
    """Apply zero-mean-in-log multiplicative noise to a nonnegative measurement.

    Used to turn a perfectly-observed telemetry count/rate into a noisy one:
    value * exp(N(0, std)). std=0 returns value unchanged (perfect telemetry).
    """

    if std <= 0.0:
        return value
    factor = float(rng.lognormal(mean=0.0, sigma=std))
    return max(0.0, value * factor)


def write_csv(path: str | os.PathLike[str], rows: Iterable[Mapping[str, object]], fieldnames: Sequence[str]) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})


def read_csv(path: str | os.PathLike[str]) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def stable_hash_int(text: str) -> int:
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_000_007
    return value
