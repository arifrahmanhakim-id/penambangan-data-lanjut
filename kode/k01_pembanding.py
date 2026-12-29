"""Seberapa besar nilai tambah model dibandingkan dengan aturan sederhana?"""
import numpy as np
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien)
Xl, yl, Xu, yu = X.iloc[latih], y.iloc[latih], X.iloc[uji], y.iloc[uji].to_numpy()
print(f"kunjungan {len(y)}, pasien {pasien.nunique()}")
print(f"kembali dalam 30 hari pada data uji {yu.sum()} dari {len(yu)} ({yu.mean():.3f})")

K = list(X.select_dtypes("category").columns)
N = [k for k in X.columns if k not in K]
ubah = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore", min_frequency=50), K), (StandardScaler(), N))
acak = np.random.default_rng(7)
skor = {
    "Undian acak": acak.random(len(uji)),
    "Aturan riwayat rawat inap": Xu.number_inpatient + acak.random(len(uji)) * 0.01,
    "Regresi logistik": make_pipeline(ubah, LogisticRegression(C=0.1, max_iter=1000))
        .fit(Xl, yl).predict_proba(Xu)[:, 1],
    "LightGBM": model().fit(Xl, yl).predict_proba(Xu)[:, 1],
}

def teratas(s, bagian):
    """Presisi, recall, dan lift pada kapasitas terbatas."""
    k = int(round(bagian * len(s)))
    kena = yu[np.argsort(-np.asarray(s))[:k]].sum()
    return kena, kena / k, kena / yu.sum(), kena / k / yu.mean()

print(f"\ntindak lanjut untuk 10% pasien, yaitu {round(0.1 * len(uji))} orang")
print("cara memilih               kasus  presisi  recall  lift")
for nama, s in skor.items():
    a, b, c, e = teratas(s, 0.10)
    print(f"{nama:<26} {a:5d} {b:8.3f} {c:7.3f} {e:5.2f}")

print("\nrecall menurut kapasitas")
bagian = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.75]
print("kapasitas " + " ".join(f"{b:5.2f}" for b in bagian))
for nama, s in skor.items():
    print(f"{nama:<26}" + " ".join(f"{teratas(s, b)[2]:.3f}" for b in bagian))
