"""Deliberately bad or degraded audio for checks 9 and 10."""

import numpy as np
from scipy.signal import resample_poly


def silence(sample_rate: int, seconds: float) -> np.ndarray:
    return np.zeros(int(sample_rate * seconds))


def noise_like(x: np.ndarray, seed: int) -> np.ndarray:
    """White noise alone, as loud as x."""
    power = np.sqrt(np.mean(x**2))
    return np.random.default_rng(seed).normal(0, power, len(x))


def add_noise(x: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    scale = 10 ** (-snr_db / 20)
    return x + noise_like(x, seed) * scale


def cut(x: np.ndarray, keep: float) -> np.ndarray:
    return x[: int(len(x) * keep)]


def telephone(x: np.ndarray, sample_rate: int) -> np.ndarray:
    """Down to 8 kHz and back."""
    low = resample_poly(x, 8000, sample_rate)
    return np.asarray(resample_poly(low, sample_rate, 8000))[: len(x)]
