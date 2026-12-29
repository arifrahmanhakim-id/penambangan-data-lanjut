"""Uji mundur 24 jam ke depan pada dua belas stasiun, dipakai beberapa program Bab 11."""
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from data_udara import DATA

H, KONTEKS = 24, 672
def deret(polutan):
    """Matriks jam x stasiun; celah diisi nilai terakhir agar tidak mengintip masa depan."""
    d = pl.read_parquet(DATA / "udara_bersih.parquet").pivot("station", index="waktu", values=polutan).sort("waktu")
    return d["waktu"].to_numpy(), d.drop("waktu").fill_null(strategy="forward").fill_null(strategy="backward").to_numpy(), d.columns[1:]

def asal_uji(w, setiap=6):
    """Titik awal ramalan pada tahun terakhir, setiap enam hari pukul 00."""
    mulai = np.searchsorted(w, np.datetime64("2016-03-01"))
    return np.arange(mulai, len(w) - H, 24 * setiap)

def fitur(Y, w, asal):
    """Satu baris per asal, stasiun, dan langkah, tanpa nilai sesudah asal."""
    X = []
    for t in asal:
        L = Y[t - KONTEKS:t]
        jam = np.arange(H)
        tetap = np.column_stack([L[-1], L[-3:].mean(0), L[-24:].mean(0),
                                 L[-168:].mean(0), L[-24:].std(0)])
        for s in range(Y.shape[1]):
            X.append(np.column_stack([np.repeat(tetap[s][None], H, 0), L[-24:, s], L[-48:-24, s], L[-168:-144, s],
                                      L.reshape(-1, 24, Y.shape[1])[:, :, s].mean(0), jam, np.full(H, (w[t] - w[t].astype("datetime64[Y]")) / np.timedelta64(1, "D")),
                                      np.full(H, L[-1].mean())]))
    return np.concatenate(X)

def jawaban(Y, asal):
    return np.stack([Y[t:t + H].T for t in asal])            # asal x stasiun x langkah

def latih_boosting(Y, w, **atur):
    asal = np.arange(KONTEKS, asal_uji(w)[0] - H, 24)
    m = LGBMRegressor(**{**dict(n_estimators=300, learning_rate=0.05, min_child_samples=100, objective="l1", random_state=7, n_jobs=4, verbose=-1), **atur})
    return m.fit(fitur(Y, w, asal), jawaban(Y, asal).ravel())
