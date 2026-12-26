import numpy as np

from voishy_scoring import perturb


def test_perturb_snr():
    x = 0.3 * np.sin(np.linspace(0, 2000, 16000))
    noisy = perturb.add_noise(x, 20, seed=0)
    snr = 10 * np.log10(np.mean(x**2) / np.mean((noisy - x) ** 2))
    assert abs(snr - 20) < 0.5


def test_other_shapes():
    x = np.ones(16000)
    assert not perturb.silence(16000, 2).any() and len(perturb.silence(16000, 2)) == 32000
    assert len(perturb.cut(x, 0.2)) == 3200
    assert len(perturb.telephone(x, 16000)) == 16000
    assert len(perturb.noise_like(x, seed=0)) == 16000
