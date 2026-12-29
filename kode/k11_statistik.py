"""Kestasioneran, pemulusan eksponensial, dan ARIMA pada kadar PM2,5 harian."""
import warnings
import numpy as np
import polars as pl
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from data_udara import DATA
warnings.filterwarnings("ignore")

d = (pl.read_parquet(DATA / "udara_bersih.parquet").filter(pl.col("station") == "Dongsi").sort("waktu")
     .group_by_dynamic("waktu", every="1d").agg(pl.col("PM2.5").mean()))
y = np.log(d["PM2.5"].interpolate().forward_fill().backward_fill().to_numpy()); w = d["waktu"].to_numpy()
latih = y[w < np.datetime64("2016-03-01")]; n = len(latih)
print(f"hari latih {n}, hari uji {len(y) - n}\n\nderet                      nilai p ADF   nilai p KPSS")
jalan = np.cumsum(np.random.default_rng(7).normal(size=n))
for nama, s in (("log PM2,5 harian", latih), ("jalan acak", jalan), ("jalan acak, diselisihkan", np.diff(jalan))):
    print(f"{nama:<26} {adfuller(s)[1]:11.3f} {kpss(s, nlags='auto')[1]:14.3f}")
print("\njarak (hari)              1      2      3      4      7")
for nama, f in (("autokorelasi", acf(latih, nlags=7)), ("autokorelasi parsial", pacf(latih, nlags=7))):
    print(f"{nama:<20}" + "".join(f"{f[k]:7.2f}" for k in (1, 2, 3, 4, 7)))
print(f"batas kebetulan +-{1.96 / np.sqrt(n):.2f}")

print("\nmodel              AIC   p Ljung-Box   galat 1 hari   galat 3 hari")
def uji(ramal):
    """Galat mutlak rata-rata dalam satuan log untuk ramalan satu dan tiga hari."""
    return [np.mean([abs(ramal(t, h) - y[t + h - 1]) for t in range(n, len(y) - 3, h)]) for h in (1, 3)]
print(f"{'nilai terakhir':<34}" + "".join(f"{g:13.3f}" for g in uji(lambda t, h: y[t - 1])))
print(f"{'rata-rata latih':<34}" + "".join(f"{g:13.3f}" for g in uji(lambda t, h: latih.mean())))
for o in ((0, 1, 1), (1, 0, 0), (3, 0, 0), (1, 0, 1), (2, 0, 2), (6, 0, 6)):
    m = ARIMA(latih, order=o).fit(); P = m.append(y[n:])
    satu = np.mean(np.abs(P.predict(n, len(y) - 1)[:len(y) - 3 - n] - y[n:len(y) - 3]))
    tiga = np.mean([abs(m.apply(y[:t]).forecast(3)[2] - y[t + 2]) for t in range(n, len(y) - 3, 3)])
    print(f"ARIMA{str(o).replace(' ', ''):<10} {m.aic:7.1f} {acorr_ljungbox(m.resid[1:], [10], model_df=o[0] + o[2] if o[0] + o[2] < 10 else 0)['lb_pvalue'].iloc[0]:13.3f} {satu:12.3f} {tiga:12.3f}", flush=True)
m = ARIMA(latih, order=(1, 0, 1)).fit(); print("\nARIMA(1,0,1): " + ", ".join(f"{a} {b:.3f}" for a, b in zip(("rata-rata", "phi", "theta", "ragam"), m.params)))
