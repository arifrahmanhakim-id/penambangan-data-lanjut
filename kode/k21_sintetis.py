"""Membuat data tiruan dengan tiga cara, lalu mengukur kegunaan dan kebocorannya"""
import numpy as np
from lightgbm import LGBMClassifier
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from data_mahasiswa import muat

_, d, hasil = muat(); KOLOM = ["Age at enrollment", "Admission grade", "Previous qualification (grade)", "Gender", "Scholarship holder", "Tuition fees up to date", "Debtor", "Displaced", "Curricular units 1st sem (enrolled)", "Curricular units 1st sem (approved)", "Curricular units 1st sem (grade)", "Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)"]
D = np.column_stack([d[KOLOM].to_numpy(float), (hasil == "Dropout").to_numpy(float)]); a = np.random.default_rng(7); u = a.permutation(len(D)); L, U = D[u[:len(D) // 2]], D[u[len(D) // 2:]]; n, k = L.shape
def terpisah(L): return np.column_stack([a.choice(L[:, j], n) for j in range(k)])
def kopula(L):
    """Peringkat setiap kolom dijadikan normal, kaitannya ditiru, lalu dikembalikan ke nilai asal."""
    Z = np.column_stack([norm.ppf((rankdata(L[:, j], "ordinal") - .5) / n) for j in range(k)]); S = a.multivariate_normal(np.zeros(k), np.corrcoef(Z.T), n, method="eigh"); return np.column_stack([np.quantile(L[:, j], norm.cdf(S[:, j]), method="inverted_cdf") for j in range(k)])
def pohon(L, daun):
    """Pohon memilih daun, lalu nilai kolom diundi dari isi daun itu."""
    S = np.zeros_like(L); S[:, 0] = a.choice(L[:, 0], n)
    for j in range(1, k):
        t = DecisionTreeRegressor(min_samples_leaf=daun, random_state=7)
        t.fit(L[:, :j], L[:, j]); g, h = t.apply(L[:, :j]), t.apply(S[:, :j])
        for x in np.unique(h):
            S[h == x, j] = a.choice(L[g == x, j], (h == x).sum())
    return S
def nilai(S): return roc_auc_score(U[:, -1], LGBMClassifier(n_estimators=100, learning_rate=.05, num_leaves=15, min_child_samples=20, random_state=7, n_jobs=2, verbose=-1).fit(S[:, :-1], S[:, -1]).predict_proba(U[:, :-1])[:, 1])
s = StandardScaler().fit(L); jarak = lambda A, B: NearestNeighbors(n_neighbors=1).fit(s.transform(B)).kneighbors(s.transform(A))[0].ravel(); C = np.corrcoef(L.T)
print(f"baris asli {n}, baris yang tidak pernah dilihat pembuat tiruan {len(U)}, kolom {k}\n\ndata latih                        AUC di uji   beda korelasi   salinan persis              lebih dekat"); ragam = {"data asli": L, "kolom diundi terpisah": terpisah(L), "kopula Gauss": kopula(L), "pohon, daun 50": pohon(L, 50), "pohon, daun 5": pohon(L, 5), "pohon, daun 1": pohon(L, 1)}
for nama, S in ragam.items(): j1, j2 = jarak(S, L), jarak(S, U); m = np.sum(j1 < j2) + .5 * np.sum(j1 == j2); print(f"{nama:26s} {nilai(S):18.3f} {np.abs(np.corrcoef(S.T) - C)[np.triu_indices(k, 1)].mean():15.3f} {np.mean(j1 < 1e-9):16.3f} {m / len(S):27.3f}")
print("\npenyerang menebak apakah seseorang termasuk data asal, dari jaraknya ke data tiruan\ncara membuat              ROC-AUC penyerang   100 tebakan paling yakin benar")
for nama, S in list(ragam.items())[1:]: x = -np.r_[jarak(L, S), jarak(U, S)]; t = np.r_[np.ones(len(L)), np.zeros(len(U))]; print(f"{nama:26s} {roc_auc_score(t, x):16.3f} {t[np.argsort(-(x + a.random(len(x)) * 1e-9))[:100]].mean():30.2f}")
