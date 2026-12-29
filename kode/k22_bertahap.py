"""Belajar satu baris demi satu baris, dibandingkan dengan model yang dibekukan."""
import numpy as np
from sklearn.linear_model import SGDClassifier

def aliran(benih, n=12000):
    """Batas keputusan berputar mendadak pada baris ke-4000 dan perlahan sesudah 8000."""
    a = np.random.default_rng(benih); X = a.normal(0, 1, (n, 2)); s = np.zeros(n); s[4000:] = 1.2; s[8000:] = 1.2 + np.linspace(0, 1.2, n - 8000)
    return X, ((X[:, 0] * np.cos(s) + X[:, 1] * np.sin(s) + a.normal(0, 0.3, n)) > 0).astype(int)
def latih(X, y): return SGDClassifier(loss="log_loss", alpha=1e-3, random_state=7).fit(X, y)
R = {}
for benih in range(10):
    X, y = aliran(benih); beku = latih(X[:1000], y[:1000])
    tahap = SGDClassifier(loss="log_loss", learning_rate="constant", eta0=0.02, alpha=1e-4, random_state=7).partial_fit(X[:1000], y[:1000], classes=[0, 1])
    benar = {k: [] for k in ("dibekukan", "bertahap", "jendela 1000 baris", "semua data sejak awal")}
    for i in range(1000, len(y), 100):
        u = slice(i, i + 100)
        for k, m in (("dibekukan", beku), ("bertahap", tahap), ("jendela 1000 baris", latih(X[i - 1000:i], y[i - 1000:i])), ("semua data sejak awal", latih(X[:i], y[:i]))):
            benar[k].append((m.predict(X[u]) == y[u]).mean())
        tahap.partial_fit(X[u], y[u])
    for k, v in benar.items(): R.setdefault(k, []).append(v)
print("akurasi pada 100 baris berikutnya, sebelum baris itu dipelajari (10 ulangan)")
print("cara                     baris 1-4 ribu   sesudah berubah   4-8 ribu   8-12 ribu")
for k, v in R.items():
    v = np.mean(v, 0); print(f"{k:<24} {v[:30].mean():14.3f} {v[30:35].mean():17.3f} {v[30:70].mean():10.3f} {v[70:].mean():11.3f}")
