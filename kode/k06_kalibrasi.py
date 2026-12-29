"""Kalibrasi peluang dan pemilihan ambang berdasarkan biaya."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from data_pasien import bagi_pasien, model, muat

def ece(y, p, bagian=10):
    """Rata-rata selisih peluang dan kenyataan pada kelompok berukuran sama."""
    urut = np.array_split(np.argsort(p, kind="stable"), bagian)
    return sum(len(i) / len(p) * abs(p[i].mean() - y[i].mean()) for i in urut)

X, y, pasien, d = muat()
latih, kal, uji = bagi_pasien(X, y, pasien)
yk, yu = y.iloc[kal].to_numpy(), y.iloc[uji].to_numpy()

biasa = model().fit(X.iloc[latih], y.iloc[latih])
bobot = model(class_weight="balanced").fit(X.iloc[latih], y.iloc[latih])
sk, su = (bobot.predict_proba(X.iloc[i])[:, 1] for i in (kal, uji))
logit = lambda p: np.log(p / (1 - p)).reshape(-1, 1)
platt = LogisticRegression(C=1e6).fit(logit(sk), yk)
iso = IsotonicRegression(out_of_bounds="clip").fit(sk, yk)
P = {"Tanpa bobot": biasa.predict_proba(X.iloc[uji])[:, 1],
     "Dengan bobot kelas": su,
     "Bobot + Platt": platt.predict_proba(logit(su))[:, 1],
     "Bobot + isotonik": iso.predict(su)}

print(f"kenyataan: {yu.mean():.3f} kembali dalam 30 hari")
print("model               rata-rata  Brier    ECE  ROC-AUC")
for n, p in P.items():
    print(f"{n:<19} {p.mean():9.3f} {brier_score_loss(yu, p):6.4f}"
          f" {ece(yu, p):6.4f} {roc_auc_score(yu, p):8.3f}")
print(f"{'Selalu 0,114':<19} {y.iloc[latih].mean():9.3f}"
      f" {np.mean((yu - y.iloc[latih].mean()) ** 2):6.4f}")

print("\ndiagram keandalan (prediksi, kenyataan)")
for n in ("Dengan bobot kelas", "Bobot + Platt"):
    p = P[n]
    print(n, " ".join(f"({p[i].mean():.3f},{yu[i].mean():.3f})"
                      for i in np.array_split(np.argsort(p, kind="stable"), 10)))

# Biaya rekaan: tindak lanjut 1 satuan, mencegah 25% kasus yang nilainya 20 satuan
BIAYA, NILAI, MANJUR = 1.0, 20.0, 0.25
ambang = BIAYA / (NILAI * MANJUR)
print(f"\nambang menurut biaya {ambang:.2f}")
print("aturan                       dihubungi  tepat  manfaat bersih per 1000")
def manfaat(pilih):
    return 1000 * (NILAI * MANJUR * yu[pilih].sum() - BIAYA * pilih.sum()) / len(yu)
q = P["Bobot + Platt"]
for n, pilih in (("tidak ada", np.zeros(len(yu), bool)), ("semua pasien", np.ones(len(yu), bool)),
                 ("tanpa kalibrasi, 0,50", su >= 0.5), ("tanpa kalibrasi, 0,20", su >= ambang),
                 ("terkalibrasi, 0,50", q >= 0.5), ("terkalibrasi, 0,20", q >= ambang)):
    tepat = yu[pilih].mean() if pilih.any() else 0
    print(f"{n:<27} {pilih.mean():10.3f} {tepat:6.3f} {manfaat(pilih):12.1f}")
