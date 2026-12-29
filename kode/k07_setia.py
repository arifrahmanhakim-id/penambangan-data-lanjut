"""Menguji apakah penjelasan setia kepada modelnya, dengan menghapus alasan dan mengacak label"""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from data_pasien import muat, bagi_pasien, model

X, y, pasien, _ = muat()
latih, kal, uji = bagi_pasien(X, y, pasien); a = np.random.default_rng(7)
m = model(n_estimators=150, n_jobs=2).fit(X.iloc[latih], y.iloc[latih])
U = X.iloc[uji[:4000]].reset_index(drop=True); n, k = U.shape
logit = lambda Z: m.predict(Z, raw_score=True)
S = m.predict(U, pred_contrib=True); dasar, S = S[0, -1], S[:, :-1]
selisih = np.abs(S.sum(1) + dasar - logit(U)).max()
print(f"kunjungan {n}, kolom {k}, "
      f"selisih jumlah sumbangan dengan logit {selisih:.1e}")

def ganti(urut, q, ulang=3):
    """Mengganti q kolom pertama setiap pasien dengan nilai pasien lain."""
    hasil = np.zeros(n)
    for _ in range(ulang):
        Z = U.copy()
        for j, nama in enumerate(U.columns):
            pilih = (urut[:, :q] == j).any(1)
            if pilih.any():
                lain = U[nama].iloc[a.integers(n, size=n)].reset_index(drop=True); Z[nama] = U[nama].where(~pilih, lain)
        hasil += logit(Z) / ulang
    return hasil

tinggi = np.argsort(-logit(U))[:800]; P = logit(U)
cara = {"SHAP per pasien": np.argsort(-S, 1), "kolom penting umum": np.tile(np.argsort(-np.abs(S).mean(0)), (n, 1)), "acak": np.array([a.permutation(k) for _ in range(n)])}
print("\npenurunan logit rata-rata pada 800 pasien berisiko tertinggi")
print("kolom dihapus           1      3      5     10     semua")
for nama, u in cara.items():
    print(f"{nama:20s}", " ".join(f"{(P - ganti(u, q))[tinggi].mean():6.3f}" for q in (1, 3, 5, 10)), f"{(P - ganti(u, k))[tinggi].mean():9.3f}")

print("\nuji label acak")
ya = y.iloc[latih].to_numpy().copy(); a.shuffle(ya)
ma = model(n_estimators=150, n_jobs=2).fit(X.iloc[latih], ya); Sa = ma.predict(U, pred_contrib=True)[:, :-1]
m2 = model(n_estimators=150, n_jobs=2, random_state=8).fit(X.iloc[latih], y.iloc[latih]); S2 = m2.predict(U, pred_contrib=True)[:, :-1]
for nama, B, mm in (("benih lain, label asli", S2, m2), ("label diacak", Sa, ma)):
    print(f"{nama:24s} AUC {roc_auc_score(y.iloc[uji], mm.predict_proba(X.iloc[uji])[:, 1]):.3f}, korelasi peringkat umum {spearmanr(np.abs(S).mean(0), np.abs(B).mean(0))[0]:.3f}, per pasien {np.mean([spearmanr(S[i], B[i])[0] for i in range(500)]):.3f}, besar sumbangan {np.abs(B).sum(1).mean():.2f}")
print("enam kolom teratas, label asli ", ", ".join(U.columns[np.argsort(-np.abs(S).mean(0))[:6]]))
print("enam kolom teratas, label acak ", ", ".join(U.columns[np.argsort(-np.abs(Sa).mean(0))[:6]]))
