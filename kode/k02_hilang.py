"""Mengisi PM2.5 yang sengaja dikosongkan, terpencar dan berupa celah panjang."""
import numpy as np
from data_udara import muat

d = muat()
nama = d["station"].unique(maintain_order=True).to_list()
A = np.column_stack([d.filter(d["station"] == s)["PM2.5"].to_numpy() for s in nama]).astype(float)
T, S = A.shape
acak = np.random.default_rng(7)

def terpencar(bagian=0.05):
    return (acak.random(A.shape) < bagian) & ~np.isnan(A)

def celah(panjang, banyak):
    M = np.zeros(A.shape, bool)
    for _ in range(banyak):
        i, s = acak.integers(0, T - panjang), acak.integers(0, S)
        M[i:i + panjang, s] = True
    return M & ~np.isnan(A)

def maju(B):
    ada = np.where(np.isnan(B), 0, np.arange(T)[:, None])
    return B[np.maximum.accumulate(ada, axis=0), np.arange(S)]

def lurus(B):
    C = B.copy()
    for s in range(S):
        k = np.isnan(C[:, s])
        C[k, s] = np.interp(np.flatnonzero(k), np.flatnonzero(~k), C[~k, s])
    return C

def tetangga(B):
    """Rata-rata stasiun lain pada jam yang sama, disesuaikan tingkatnya."""
    pusat = np.nanmean(B, axis=0)
    r = B / pusat
    jumlah, n = np.nansum(r, axis=1, keepdims=True), (~np.isnan(r)).sum(1, keepdims=True)
    lain = (jumlah - np.nan_to_num(r)) / np.maximum(n - ~np.isnan(r), 1)
    return np.where(np.isnan(B), lain * pusat, B)

cara = {"rata-rata stasiun": lambda B: np.where(np.isnan(B), np.nanmean(B, axis=0), B),
        "nilai terakhir": maju, "garis lurus": lurus, "stasiun tetangga": tetangga}
uji = {"terpencar": terpencar(), "celah 6 jam": celah(6, 3000), "celah 48 jam": celah(48, 400)}
print("galat mutlak rata-rata PM2.5")
print(f"{'cara':<20}" + "".join(f"{u:>14}" for u in uji))
for c, f in cara.items():
    baris = f"{c:<20}"
    for M in uji.values():
        B = np.where(M, np.nan, A)
        baris += f"{np.nanmean(np.abs(f(B)[M] - A[M])):14.1f}"
    print(baris)
print("nilai diuji", {u: int(M.sum()) for u, M in uji.items()})
