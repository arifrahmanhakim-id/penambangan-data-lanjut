"""Mencari perubahan terkecil yang membalik keputusan, dengan dan tanpa batas kewajaran."""
from itertools import combinations
import numpy as np
import pandas as pd
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
m = model().fit(X.iloc[latih], y.iloc[latih])
AMBANG = 0.20
p = m.predict_proba(X.iloc[uji])[:, 1]
pilih = np.random.default_rng(7).choice(uji[(p >= AMBANG)], 200, replace=False)
RIWAYAT = ["number_inpatient", "number_emergency", "number_outpatient", "number_diagnoses"]
LAYANAN = {"time_in_hospital": range(1, 15), "num_lab_procedures": range(5, 90, 10), "num_medications": range(2, 40, 4),
           "insulin": ["No", "Steady", "Up", "Down"], "change": ["No", "Ch"], "diabetesMed": ["No", "Yes"]}
def calon(baris, pilihan, banyak):
    for ks in combinations(pilihan, banyak):
        for v in np.array(np.meshgrid(*[np.array(list(pilihan[k]), object) for k in ks], indexing="ij"), object).reshape(banyak, -1).T:
            if all(baris[k] != a for k, a in zip(ks, v)):
                yield dict(zip(ks, v))
def cari(baris, pilihan):
    for banyak in (1, 2):
        C = list(calon(baris, pilihan, banyak))
        D = pd.concat([baris.to_frame().T] * len(C), ignore_index=True)
        for k in pilihan:
            D[k] = [c.get(k, baris[k]) for c in C]
        D = D.astype({k: X[k].dtype for k in X.columns})
        q = m.predict_proba(D)[:, 1]
        if q.min() < AMBANG:
            return banyak, C[int(q.argmin())], q.min()
    return 0, None, None
SEMUA = {**{k: range(0, 6) if k != "number_diagnoses" else range(1, 17) for k in RIWAYAT}, "time_in_hospital": range(1, 15), "num_medications": range(2, 40, 4)}
print(f"pasien di atas ambang {AMBANG}: {(p >= AMBANG).sum()}, diperiksa {len(pilih)}")
print("kolom yang boleh diubah      satu perubahan   dua perubahan   tidak ditemukan")
contoh = {}
for nama, pilihan in (("semua, termasuk riwayat", SEMUA), ("hanya layanan saat ini", LAYANAN)):
    H = [cari(X.iloc[i], pilihan) for i in pilih]
    n = np.bincount([h[0] for h in H], minlength=3) / len(H)
    print(f"{nama:<28} {n[1]:10.3f} {n[2]:15.3f} {n[0]:15.3f}", flush=True)
    contoh[nama] = H
j = next(k for k in range(len(pilih)) if contoh["semua, termasuk riwayat"][k][0] == 1 and contoh["hanya layanan saat ini"][k][0] == 1)
b = X.iloc[pilih[j]]
print(f"\ncontoh pasien, peluang {m.predict_proba(X.iloc[[pilih[j]]])[0, 1]:.3f}")
for nama, H in contoh.items():
    print(f"{nama}: " + ", ".join(f"{k} {b[k]} -> {v}" for k, v in H[j][1].items()) + f", peluang menjadi {H[j][2]:.3f}")
