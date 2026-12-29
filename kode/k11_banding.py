"""Enam peramal pada uji mundur yang sama."""
import time
import numpy as np
import torch
from chronos import BaseChronosPipeline
from statsmodels.tsa.forecasting.theta import ThetaModel
from data_ramalan import H, KONTEKS, asal_uji, deret, fitur, jawaban, latih_boosting

chronos = BaseChronosPipeline.from_pretrained(
    "amazon/chronos-bolt-small", device_map="cpu")
def theta(y):
    return np.asarray(ThetaModel(y + 1.0, period=24, method="additive").fit().forecast(H)) - 1.0
for polutan in ("O3", "PM2.5"):
    w, Y, nama = deret(polutan)
    asal = asal_uji(w); A = jawaban(Y, asal)
    skala = np.abs(Y[24:asal[0]] - Y[:asal[0] - 24]).mean(0)[None, :, None]
    P, detik = {}, {}
    def catat(nama_, f):
        t = time.perf_counter(); P[nama_] = np.maximum(f(), 0); detik[nama_] = time.perf_counter() - t
    catat("nilai terakhir", lambda: np.stack([np.repeat(Y[t - 1][:, None], H, 1) for t in asal]))
    catat("jam yang sama kemarin", lambda: np.stack([Y[t - H:t].T for t in asal]))
    catat("rata-rata per jam, 28 hari", lambda: np.stack([Y[t - KONTEKS:t].reshape(-1, 24, Y.shape[1]).mean(0).T for t in asal]))
    catat("Theta", lambda: np.stack([[theta(Y[t - KONTEKS:t, s]) for s in range(Y.shape[1])] for t in asal]))
    m = latih_boosting(Y, w)
    catat("LightGBM", lambda: m.predict(fitur(Y, w, asal)).reshape(A.shape))
    konteks = torch.tensor(np.concatenate([Y[t - KONTEKS:t].T for t in asal]), dtype=torch.float32)
    catat("Chronos-Bolt, tanpa dilatih", lambda: chronos.predict_quantiles(konteks, prediction_length=H, quantile_levels=[0.5])[0][..., 0].numpy().reshape(A.shape))
    print(f"\n{polutan}: {len(asal)} titik awal x {Y.shape[1]} stasiun x {H} jam")
    print("                                              MAE menurut jarak     bagian\nperamal                          MAE    MASE  jam 1-6  jam 19-24   terbaik")
    G = {k: np.abs(p - A) for k, p in P.items()}
    menang = np.argmin([g.mean((1, 2)) for g in G.values()], 0)
    for j, (k, g) in enumerate(G.items()):
        print(f"{k:<29} {g.mean():6.1f} {(g / skala).mean():7.3f} {g[..., :6].mean():8.1f} {g[..., 18:].mean():10.1f} {(menang == j).mean():9.2f}")
    kuartal = np.array_split(np.arange(len(asal)), 4)
    print("MASE per kuartal, LightGBM lalu Chronos", " ".join(f"{(G['LightGBM'] / skala)[k].mean():.2f}/{(G['Chronos-Bolt, tanpa dilatih'] / skala)[k].mean():.2f}" for k in kuartal))
    np.savez_compressed(f"../data/ramalan_{polutan}.npz", A=A, **{k.replace(" ", "_"): p for k, p in P.items()})
