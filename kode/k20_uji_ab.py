"""Ukuran sampel uji A/B, dan akibat mengintip hasil setiap hari."""
import numpy as np
from scipy.stats import norm

def sampel(p0, p1, alfa=0.05, daya=0.8):
    """Banyaknya orang per kelompok untuk membedakan dua proporsi."""
    z = norm.ppf(1 - alfa / 2) + norm.ppf(daya)
    return int(np.ceil(z ** 2 * (p0 * (1 - p0) + p1 * (1 - p1)) / (p1 - p0) ** 2))
print("dari 10% menjadi   orang per kelompok")
for p in (0.15, 0.12, 0.11, 0.105): print(f"{100 * p:<18.1f} {sampel(0.10, p):18d}")
a = np.random.default_rng(7); HARI, ULANG, PER = 28, 5000, 200
def jalankan(p0, p1):
    x, y = a.binomial(PER, p0, (ULANG, HARI)).cumsum(1), a.binomial(PER, p1, (ULANG, HARI)).cumsum(1)
    n = PER * np.arange(1, HARI + 1); p = (x + y) / (2 * n)
    return (y - x) / n / np.sqrt(2 * p * (1 - p) / n)
Z = jalankan(0.1, 0.1); batas = norm.ppf(0.975)
print("\ntanpa perbedaan sama sekali, dinyatakan berbeda")
print(f"dilihat sekali pada hari ke-28                 {(abs(Z[:, -1]) > batas).mean():.3f}")
for k, nama in ((7, "dilihat setiap minggu, berhenti bila z > 1,96"), (1, "dilihat setiap hari, berhenti bila z > 1,96")):
    print(f"{nama:<46} {(abs(Z[:, k - 1::k]) > batas).any(1).mean():.3f}")
print(f"{'dilihat setiap hari, batas z > 3':<46} {(abs(Z) > 3).any(1).mean():.3f}")
W = jalankan(0.1, 0.12)
print("\nbila bedanya nyata, 10% lawan 12%, ditemukan")
print(f"{'dilihat sekali pada hari ke-28':<46} {(W[:, -1] > batas).mean():.3f}\n{'dilihat setiap hari, batas z > 3':<46} {(W > 3).any(1).mean():.3f}")
