"""Mengenali sepuluh jenis suara dengan MFCC dan dengan model yang sudah terlatih."""
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from suara import LAJU, muat, ringkas
BERKAS = Path(__file__).resolve().parents[1] / "data" / "fitur_suara.npz"; NAMA = "MIT/ast-finetuned-audioset-10-10-0.4593"
X, d = muat(); y, lipat = d.category.to_numpy(), d.fold.to_numpy()
def ganggu(X, snr, benih=7):
    """Menambah derau acak dengan perbandingan daya tertentu (desibel)."""
    acak = np.random.default_rng(benih); p = (X ** 2).mean(1, keepdims=True); return X + acak.normal(size=X.shape).astype(np.float32) * np.sqrt(p / 10 ** (snr / 10))
def ast(X):
    import torch; from transformers import ASTModel, AutoFeatureExtractor
    torch.set_num_threads(4); o, m = AutoFeatureExtractor.from_pretrained(NAMA), ASTModel.from_pretrained(NAMA).eval(); h = []
    with torch.no_grad():
        for i in range(0, len(X), 8): h.append(m(**o(list(X[i:i + 8]), sampling_rate=LAJU, return_tensors="pt")).pooler_output.numpy())
    return np.concatenate(h)
if not BERKAS.exists(): np.savez_compressed(BERKAS, bersih=ast(X), derau=ast(ganggu(X[::4], 0)))
T = np.load(BERKAS); F = np.array([ringkas(x) for x in X]); LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
def nilai(F, buat, U=None):
    q = np.empty(len(y), object); U = F if U is None else U
    for k in range(1, 6): q[lipat == k] = buat().fit(F[lipat != k], y[lipat != k]).predict(U[lipat == k])
    return q
print(f"rekaman {len(X)}, jenis {len(set(y))}, berkas asal {d.src_file.nunique()}")
print("\nfitur                         model               akurasi")
for a, G, b, m in (("MFCC, 60 angka", F, "regresi logistik", LR), ("MFCC, 60 angka", F, "SVM", lambda: make_pipeline(StandardScaler(), SVC(C=10))), ("MFCC, 60 angka", F, "random forest", lambda: RandomForestClassifier(400, random_state=7, n_jobs=2)),
                   ("model terlatih, 768 angka", T["bersih"], "regresi logistik", LR)): print(f"{a:<29} {b:<18} {np.mean(nilai(G, m) == y):8.3f}")
P = np.array([ringkas(x[i:i + LAJU]) for x in X for i in range(0, 5 * LAJU, LAJU)]); yp, lp = np.repeat(y, 5), np.repeat(lipat, 5)
def potong(cara): return np.mean([RandomForestClassifier(300, random_state=7, n_jobs=2).fit(P[l], yp[l]).score(P[u], yp[u]) for l, u in cara])
print("\npotongan satu detik, random forest"); print(f"dibagi acak per potongan      {potong(StratifiedKFold(5, shuffle=True, random_state=7).split(P, yp)):.3f}\ndibagi menurut berkas asal    {potong([(np.flatnonzero(lp != k), np.flatnonzero(lp == k)) for k in range(1, 6)]):.3f}")
i = np.arange(0, len(X), 4); print("\nderau setara daya suara (0 dB), 100 rekaman   bersih   berderau")
def tahan(F, U): M = {k: LR().fit(F[lipat != k], y[lipat != k]) for k in range(1, 6)}; return np.mean([M[lipat[j]].predict(F[j:j + 1])[0] == y[j] for j in i]), np.mean([M[lipat[j]].predict(U[n:n + 1])[0] == y[j] for n, j in enumerate(i)])
D = np.array([ringkas(x) for x in ganggu(X[::4], 0)]); G2 = np.array([ringkas(x) for x in ganggu(X, 0, 8)])
for a, F_, U in (("MFCC", F, D), ("model terlatih", T["bersih"], T["derau"])): b, c = tahan(F_, U); print(f"{a:<45} {b:6.2f} {c:10.2f}")
M = {k: LR().fit(np.r_[F[lipat != k], G2[lipat != k]], np.r_[y[lipat != k], y[lipat != k]]) for k in range(1, 6)}
print(f"{'MFCC, derau ikut dilatihkan':<45} {np.mean([M[lipat[j]].predict(F[j:j + 1])[0] == y[j] for j in i]):6.2f} {np.mean([M[lipat[j]].predict(D[n:n + 1])[0] == y[j] for n, j in enumerate(i)]):10.2f}")
q = nilai(F, lambda: make_pipeline(StandardScaler(), SVC(C=10))); print("\nkekeliruan tersering MFCC dan SVM")
from collections import Counter
for (a, b), c in Counter((a, b) for a, b in zip(y, q) if a != b).most_common(5): print(f"{a:<15} dikira {b:<15} {c}")
