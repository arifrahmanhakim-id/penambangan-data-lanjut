"""Conformal prediction untuk kelas dan untuk lama rawat, dari nol dan dengan MAPIE."""
import numpy as np
from lightgbm import LGBMRegressor
from mapie.regression import ConformalizedQuantileRegressor, SplitConformalRegressor
from data_pasien import bagi_pasien, model, muat

def batas(skor, alfa):
    """Kuantil konformal dengan koreksi jumlah sampel terbatas."""
    n = len(skor)
    k = int(np.ceil((n + 1) * (1 - alfa)))
    return np.sort(skor)[k - 1] if k <= n else np.inf

X, y, pasien, d = muat()
latih, kal, uji = bagi_pasien(X, y, pasien)
print("contoh kecil, batas =", batas(np.array([1, 2, 2, 3, 3, 4, 5, 6, 9]), 0.2))

# 1. Himpunan prediksi: pasien kembali (1) atau tidak (0)
ALFA = 0.10
m = model().fit(X.iloc[latih], y.iloc[latih])
pk, pu = m.predict_proba(X.iloc[kal]), m.predict_proba(X.iloc[uji])
yk, yu = y.iloc[kal].to_numpy(), y.iloc[uji].to_numpy()
skor = 1 - pk[np.arange(len(yk)), yk]
umum = np.full(2, batas(skor, ALFA))
per_kelas = np.array([batas(skor[yk == c], ALFA) for c in (0, 1)])
print("\nhimpunan     cakupan  tidak  kembali  isi satu  isi dua  kosong")
for nama, q in (("umum", umum), ("per kelas", per_kelas)):
    S = 1 - pu <= q
    kena = S[np.arange(len(yu)), yu]
    isi = S.sum(1)
    print(f"{nama:<12} {kena.mean():7.3f} {kena[yu == 0].mean():6.3f} {kena[yu == 1].mean():8.3f}"
          f" {(isi == 1).mean():9.3f} {(isi == 2).mean():8.3f} {(isi == 0).mean():7.3f}")

# 2. Rentang lama rawat, hanya dari keterangan saat pasien masuk
AWAL = ["race", "gender", "age", "admission_type_id", "admission_source_id",
        "medical_specialty", "number_outpatient", "number_emergency", "number_inpatient"]
F, hari = X[AWAL], d.time_in_hospital.to_numpy(float)
atur = dict(n_estimators=200, learning_rate=0.05, min_child_samples=80,
            random_state=7, n_jobs=4, verbose=-1)
titik = LGBMRegressor(**atur).fit(F.iloc[latih], hari[latih])
r = batas(np.abs(hari[kal] - titik.predict(F.iloc[kal])), ALFA)
tebak = titik.predict(F.iloc[uji])
rentang = {"mutlak, dari nol": (tebak - r, tebak + r)}
s = SplitConformalRegressor(titik, confidence_level=1 - ALFA, prefit=True)
s.conformalize(F.iloc[kal], hari[kal])
i = s.predict_interval(F.iloc[uji])[1][:, :, 0]
rentang["mutlak, MAPIE"] = (i[:, 0], i[:, 1])
kuantil = [LGBMRegressor(objective="quantile", alpha=a, **atur).fit(F.iloc[latih], hari[latih])
           for a in (ALFA / 2, 1 - ALFA / 2, 0.5)]
c = ConformalizedQuantileRegressor(kuantil, confidence_level=1 - ALFA, prefit=True)
c.conformalize(F.iloc[kal], hari[kal])
i = c.predict_interval(F.iloc[uji])[1][:, :, 0]
rentang["kuantil, MAPIE"] = (i[:, 0], i[:, 1])
print(f"\nlama rawat rata-rata {hari[uji].mean():.2f} hari, setengah lebar r = {r:.2f}")
print(f"galat mutlak rata-rata model {np.abs(hari[uji] - tebak).mean():.2f},"
      f" menebak median {np.abs(hari[uji] - np.median(hari[latih])).mean():.2f}")
pernah = d.number_inpatient.iloc[uji].to_numpy() >= 3
print("rentang            cakupan  lebar  belum/jarang  sering dirawat")
for n, (a, b) in rentang.items():
    a, b = np.clip(a, 1, 14), np.clip(b, 1, 14)
    kena = (hari[uji] >= a) & (hari[uji] <= b)
    print(f"{n:<17} {kena.mean():8.3f} {(b - a).mean():6.2f} {kena[~pernah].mean():13.3f}"
          f" {kena[pernah].mean():15.3f}")
lama = hari[uji] >= 8
print("\ncakupan pada rawat 1-7 hari dan 8-14 hari")
for n, (a, b) in rentang.items():
    kena = (hari[uji] >= a) & (hari[uji] <= b)
    print(f"{n:<17} {kena[~lama].mean():8.3f} {kena[lama].mean():8.3f}")
