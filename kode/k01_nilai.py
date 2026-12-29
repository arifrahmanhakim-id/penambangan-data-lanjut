"""Menaksir nilai proyek sebelum model dibangun, lalu menguji seberapa peka taksiran itu"""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from data_pasien import muat, bagi_pasien, model

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien)
m = model().fit(X.iloc[latih], y.iloc[latih])
skor = m.predict_proba(X.iloc[uji])[:, 1]
aturan = d.number_inpatient.to_numpy()[uji] + np.random.default_rng(7).random(len(uji)) * 1e-3
yu = y.iloc[uji].to_numpy(); n = len(yu)

def untung(skor, k, manfaat, biaya, tetap):
    """Nilai menghubungi k pasien berskor tertinggi per 1.000 kunjungan."""
    kena = yu[np.argsort(-skor, kind="stable")[:k]].sum()
    return (kena * manfaat - k * biaya) / n * 1000 - tetap

print(f"kunjungan uji {n}, laju kembali {yu.mean():.3f}")
print("\ndihubungi   presisi model   presisi aturan   titik impas biaya/manfaat")
for b in (0.02, 0.05, 0.10, 0.20, 0.40, 1.0):
    k = int(b * n); p = [yu[np.argsort(-s, kind="stable")[:k]].mean() for s in (skor, aturan)]
    print(f"{b:9.0%} {p[0]:15.3f} {p[1]:16.3f} {p[0]:20.3f}")

# satuan uang rekaan: biaya satu panggilan 1, manfaat satu perawatan ulang yang tercegah
print("\nnilai terbaik per 1.000 kunjungan, biaya panggilan 1")
print("manfaat per kasus   bagian terbaik   model   aturan   semua dihubungi")
for v in (3, 5, 8, 12):
    bagian = np.arange(0, 1.001, 0.01)
    M, A = ([untung(s, int(b * n), v, 1, 0) for b in bagian] for s in (skor, aturan))
    i = int(np.argmax(M))
    print(f"{v:17d} {bagian[i]:16.0%} {M[i]:7.1f} {max(A):8.1f} {M[-1]:17.1f}")

# ketidakpastian: manfaat tidak pernah diketahui dengan tepat
a = np.random.default_rng(7); T = 10000
v = 30 * a.beta(4, 16, T); biaya = a.uniform(0.7, 1.5, T); rawat = a.uniform(5, 25, T)
k = int(0.10 * n); km, ka = (yu[np.argsort(-s, kind="stable")[:k]].sum() / n * 1000 for s in (skor, aturan))
nilai = {"model": km * v - 100 * biaya - rawat, "aturan": ka * v - 100 * biaya}
print("\n10.000 keadaan, kapasitas 10% kunjungan")
print("pilihan     tengah       5%      95%   peluang rugi")
for nama, z in nilai.items():
    print(f"{nama:8s} {np.median(z):9.1f} {np.quantile(z, .05):8.1f} {np.quantile(z, .95):8.1f} {np.mean(z < 0):14.3f}")
print(f"peluang model lebih baik daripada aturan {np.mean(nilai['model'] > nilai['aturan']):.3f}")
for nama, z in (("manfaat per kasus", v), ("biaya panggilan", biaya), ("biaya perawatan model", rawat)):
    print(f"korelasi peringkat dengan nilai model, {nama:22s} {np.corrcoef(np.argsort(np.argsort(z)), np.argsort(np.argsort(nilai['model'])))[0, 1]:+.2f}")
