"""Menguraikan galat menjadi bias, ragam, dan derau dengan melatih model berkali-kali pada contoh yang berbeda."""
import numpy as np
from sklearn.ensemble import BaggingRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor

acak = np.random.default_rng(7)
def benar(X): return 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
U = acak.random((400, 10)); f = benar(U)
print("Fungsi Friedman, 200 baris latih, 60 contoh latih yang berbeda, ragam derau 1.0")
print("model                      bias^2   ragam   galat total")
for nama, buat in (("regresi linear", lambda s: LinearRegression()), ("pohon dangkal (2)", lambda s: DecisionTreeRegressor(max_depth=2, random_state=s)),
                   ("pohon penuh", lambda s: DecisionTreeRegressor(random_state=s)), ("bagging 100 pohon", lambda s: BaggingRegressor(DecisionTreeRegressor(), 100, n_jobs=2, random_state=s)),
                   ("random forest 100", lambda s: RandomForestRegressor(100, max_features=0.4, n_jobs=2, random_state=s)), ("boosting 200 x dalam 2", lambda s: GradientBoostingRegressor(n_estimators=200, max_depth=2, random_state=s))):
    P = []
    for s in range(60):
        A = acak.random((200, 10)); P.append(buat(s).fit(A, benar(A) + acak.normal(size=200)).predict(U))
    P = np.array(P); b, r = ((P.mean(0) - f) ** 2).mean(), P.var(0).mean()
    print(f"{nama:<25} {b:7.2f} {r:7.2f} {b + r + 1:12.2f}")
