"""Membangun boosting dari pohon satu cabang, lalu melihat akibat laju belajar."""
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from lightgbm import early_stopping, log_evaluation
from data_pasien import bagi_pasien, model, muat

x = np.array([1, 2, 3, 4, 5, 6.0])
y = np.array([10, 12, 11, 20, 22, 21.0])
f, laju = np.full(6, y.mean()), 0.5
print(f"tebakan awal {y.mean():.1f}, galat kuadrat rata-rata {((y - f) ** 2).mean():.2f}")
for putaran in range(1, 5):
    sisa = y - f
    def galat(b):
        return sum(((sisa[s] - sisa[s].mean()) ** 2).sum() for s in (x <= b, x > b))
    b = min(x[:-1], key=galat)
    f = f + laju * np.where(x <= b, sisa[x <= b].mean(), sisa[x > b].mean())
    print(f"putaran {putaran}: batas x <= {b:.0f}, tebakan {f.round(2)}, galat {((y - f) ** 2).mean():.2f}")

X, y, pasien, d = muat()
latih, val, uji = bagi_pasien(X, y, pasien)
print("\nlaju   pohon terbaik   log loss validasi   log loss latih   ROC-AUC validasi")
for laju, batas in ((0.3, 600), (0.1, 1000), (0.03, 2000)):
    m = model(learning_rate=laju, n_estimators=batas)
    m.fit(X.iloc[latih], y.iloc[latih], eval_set=[(X.iloc[val], y.iloc[val])], eval_metric="binary_logloss",
          callbacks=[early_stopping(100, verbose=False), log_evaluation(0)])
    p, q = (m.predict_proba(X.iloc[i])[:, 1] for i in (val, latih))
    print(f"{laju:<6} {m.best_iteration_:8d} {log_loss(y.iloc[val], p):18.4f} {log_loss(y.iloc[latih], q):18.4f} {roc_auc_score(y.iloc[val], p):15.3f}")
m = model(learning_rate=0.1, n_estimators=1000).fit(X.iloc[latih], y.iloc[latih])
print("\nlaju 0.1   pohon   log loss latih   log loss validasi")
for k in (10, 25, 50, 100, 200, 400, 700, 1000):
    a, b = (log_loss(y.iloc[i], m.predict_proba(X.iloc[i], num_iteration=k)[:, 1]) for i in (latih, val))
    print(f"{k:16d} {a:14.4f} {b:16.4f}")
