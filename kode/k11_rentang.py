"""Rentang ramalan 80% dan akibatnya ketika keadaan sedang bergejolak."""
import numpy as np
import torch
from chronos import BaseChronosPipeline
from data_ramalan import H, KONTEKS, asal_uji, deret, fitur, jawaban, latih_boosting

w, Y, nama = deret("PM2.5")
asal = asal_uji(w); A = jawaban(Y, asal)
F = fitur(Y, w, asal)
q = [latih_boosting(Y, w, objective="quantile", alpha=a).predict(F).reshape(A.shape) for a in (0.1, 0.9)]
konteks = torch.tensor(np.concatenate([Y[t - KONTEKS:t].T for t in asal]), dtype=torch.float32)
c = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small", device_map="cpu").predict_quantiles(
    konteks, prediction_length=H, quantile_levels=[0.1, 0.9])[0].numpy().reshape(*A.shape, 2)
def pinball(p, a):
    return np.maximum(a * (A - p), (a - 1) * (A - p)).mean()
kotor = A.mean(2) > 150
print(f"{'rentang 80%':<52}cakupan menurut keadaan")
print("                       cakupan   lebar   pinball   sangat kotor  jam 1-6  jam 19-24")
for n, (lo, hi) in {"LightGBM kuantil": q, "Chronos-Bolt": (c[..., 0], c[..., 1])}.items():
    k = (A >= lo) & (A <= hi)
    print(f"{n:<22} {k.mean():7.3f} {(hi - lo).mean():7.1f} {(pinball(lo, 0.1) + pinball(hi, 0.9)) / 2:9.2f} {k[kotor].mean():14.3f} {k[..., :6].mean():8.3f} {k[..., 18:].mean():10.3f}")
print(f"hari sangat kotor {kotor.mean():.3f} dari seluruh ramalan")
