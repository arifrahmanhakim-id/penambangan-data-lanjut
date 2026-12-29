"""Memilih cabang dengan Gini, lalu melihat pohon yang makin dalam makin menghafal."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier
from data_pasien import bagi_pasien, muat

def gini(y): p = np.mean(y); return 2 * p * (1 - p)
x, y = np.array([1, 2, 3, 4, 5, 6, 7, 8]), np.array([0, 0, 0, 1, 0, 1, 1, 1])
print(f"Gini awal {gini(y):.3f}\nbatas   Gini kiri   Gini kanan   penurunan")
for b in range(1, 8):
    k, n = y[x <= b], y[x > b]
    turun = gini(y) - (len(k) * gini(k) + len(n) * gini(n)) / 8
    print(f"x<={b} {gini(k):10.3f} {gini(n):12.3f} {turun:11.3f}")
if __name__ == "__main__":
    X, y, pasien, d = muat(); latih, val, uji = bagi_pasien(X, y, pasien)
    K = X.select_dtypes("category").columns; Z = X.copy(); Z[K] = OrdinalEncoder().fit_transform(X[K]); Z = Z.to_numpy(float); y = y.to_numpy()
    print("\nkedalaman   daun   ROC-AUC latih   ROC-AUC validasi")
    for k in (2, 4, 6, 8, 12, 16, 24, None):
        m = DecisionTreeClassifier(max_depth=k, random_state=7).fit(Z[latih], y[latih])
        a, b = (roc_auc_score(y[i], m.predict_proba(Z[i])[:, 1]) for i in (latih, val))
        print(f"{'bebas' if k is None else k:>9} {m.get_n_leaves():6d} {a:15.3f} {b:18.3f}")
