"""AdaBoost dari nol pada sepuluh titik, lalu akibat label yang keliru."""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
x = np.arange(10); y = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1]); w = np.full(10, 0.1); F = np.zeros(10)
print("putaran   aturan          galat   suara   salah gabungan")
for t in range(1, 4):
    calon = [(w[(s * np.where(x <= b, 1, -1)) != y].sum(), b, s) for b in range(9) for s in (1, -1)]
    e, b, s = min(calon, key=lambda c: round(c[0], 9)); a = 0.5 * np.log((1 - e) / e); h = s * np.where(x <= b, 1, -1)
    w = w * np.exp(-a * y * h); w /= w.sum(); F += a * h
    print(f"{t:7d}   x<={b} maka {s:+d} {e:10.3f} {a:7.3f} {(np.sign(F) != y).sum():11d}")
print("\nlabel latih yang dibalik   AdaBoost   random forest   (akurasi uji, rata-rata 20 undian)")
for r in (0, 0.1, 0.2, 0.3):
    h = []
    for i in range(20):
        a = np.random.default_rng(i); A, l = make_moons(400, noise=0.25, random_state=i); U, u = make_moons(2000, noise=0.25, random_state=900 + i)
        l = np.where(a.random(400) < r, 1 - l, l)
        h.append([m.fit(A, l).score(U, u) for m in (AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=200, random_state=i), RandomForestClassifier(200, min_samples_leaf=3, random_state=i, n_jobs=2))])
    print(f"{r:24.0%} {np.mean(h, 0)[0]:10.3f} {np.mean(h, 0)[1]:15.3f}")
