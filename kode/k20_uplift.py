"""Memilih siapa yang diajak: menurut risiko, atau menurut dampak yang diperkirakan."""
import numpy as np
from lightgbm import LGBMRegressor
from k20_kausal import N, aipw, dunia, pohon

X, t, y, d, _ = dunia(1, acak=True)                                       # dilatih dari uji acak
Xu, tu, yu, du, _ = dunia(2, acak=True)                                   # dinilai pada orang lain
tl = [LGBMRegressor(**pohon).fit(X[t == k], y[t == k]) for k in (0, 1)]
s = aipw(X, t, y, rinci=True); dr = LGBMRegressor(**{**pohon, "n_estimators": 60}).fit(X, s)
S = {"diundi": np.random.default_rng(7).random(N), "nilai diperkirakan paling tinggi": tl[1].predict(Xu), "nilai diperkirakan paling rendah": -tl[0].predict(Xu),
     "dampak, dua model": tl[1].predict(Xu) - tl[0].predict(Xu), "dampak, model kokoh ganda": dr.predict(Xu), "dampak sebenarnya": du}
def terukur(k):
    """Dampak kelompok terpilih yang terbaca dari uji acak, tanpa mengetahui dampak sebenarnya."""
    return yu[k & (tu == 1)].mean() - yu[k & (tu == 0)].mean()
print(f"dampak rata-rata semua orang {du.mean():.2f}\n\nyang diajak 20% teratas menurut       dampak sebenarnya   terbaca dari uji acak")
for k, v in S.items():
    m = v >= np.quantile(v, 0.8); print(f"{k:<36} {du[m].mean():18.2f} {terukur(m):23.2f}")
