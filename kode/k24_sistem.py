"""Inti aplikasi: fitur, pelatihan, ramalan harian, dan keputusan memberi peringatan."""
from datetime import timedelta
from pathlib import Path
import joblib
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from data_udara import DATA

RUMAH = DATA / "peringatan"
AMBANG, BIAYA_LUPUT = 75, 4                       # satu luput dianggap sama merugikannya dengan empat alarm palsu
JANJI = 0.8                                        # cakupan rentang yang dijanjikan

def tabel():
    """Satu baris per stasiun per hari: keadaan pukul 00 dan rata-rata PM2,5 pukul 07-17."""
    d = (pl.read_parquet(DATA / "udara_bersih.parquet").select("station", "waktu", "PM2.5", "CO", "NO2", "TEMP", "PRES", "DEWP", "WSPM").sort("station", "waktu")
         .with_columns(pl.col("waktu").dt.date().alias("hari"), pl.col("waktu").dt.hour().alias("jam")))
    r = lambda k, n: pl.col(k).tail(n).mean().alias(f"{k}_{n}")
    malam = d.group_by("station", "hari", maintain_order=True).agg(pl.col("PM2.5").last().alias("akhir"), *[r("PM2.5", n) for n in (3, 6, 24)], pl.col("PM2.5").tail(24).std().alias("ragam"),
        *[pl.col(k).tail(3).mean().alias(k) for k in ("CO", "NO2", "TEMP", "PRES", "DEWP", "WSPM")], (pl.col("PRES").tail(3).mean() - pl.col("PRES").head(3).mean()).alias("naik_tekanan"),
        pl.col("PM2.5").filter(pl.col("jam").is_between(7, 17)).mean().alias("siang"), pl.col("PM2.5").filter(pl.col("jam").is_between(7, 17)).count().alias("n"))
    malam = malam.with_columns(pl.col("siang").alias("siang_ini"), pl.col("siang").rolling_mean(7).over("station").alias("siang_7"))
    esok = malam.select("station",
                        (pl.col("hari") - pl.duration(days=1)).alias("hari"),
                        pl.col("siang").alias("jawab"),
                        pl.col("n").alias("n_jawab"))
    t = malam.drop("siang", "n").join(esok, on=["station", "hari"], how="left").with_columns((pl.col("hari") + pl.duration(days=1)).alias("untuk"))
    kota = t.group_by("hari").agg(pl.col("PM2.5_3").mean().alias("kota_3"))
    return t.join(kota, on="hari").with_columns(pl.col("untuk").dt.month().alias("bulan")).sort("untuk", "station")
BUKAN = {"station", "hari", "untuk", "jawab", "n_jawab"}

def latih(t):
    """Peluang melewati ambang (dikalibrasi) dan rentang (disesuaikan secara konformal)."""
    t = t.filter(pl.col("n_jawab") >= 8); kolom = [k for k in t.columns if k not in BUKAN]
    potong = t["untuk"].max() - timedelta(days=365); a, k = t.filter(pl.col("untuk") < potong), t.filter(pl.col("untuk") >= potong)
    atur = dict(n_estimators=200, learning_rate=0.04, num_leaves=15, min_child_samples=80, random_state=7, n_jobs=2, verbose=-1)
    Xa, ya, Xk, yk = a[kolom].to_numpy(), a["jawab"].to_numpy(), k[kolom].to_numpy(), k["jawab"].to_numpy()
    m = {"kolom": kolom, "kelas": LGBMClassifier(**atur).fit(Xa, ya > AMBANG)}
    for q in (0.1, 0.5, 0.9): m[q] = LGBMRegressor(objective="quantile", alpha=q, **atur).fit(Xa, ya)
    m["kalibrasi"] = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(m["kelas"].predict_proba(Xk)[:, 1], yk > AMBANG)
    luar = np.maximum(m[0.1].predict(Xk) - yk, yk - m[0.9].predict(Xk)); m["tambah"] = float(np.quantile(luar, JANJI))
    return m
def ramal(m, t):
    X = t[m["kolom"]].to_numpy(); p = m["kalibrasi"].predict(m["kelas"].predict_proba(X)[:, 1])
    b, s, a = (m[q].predict(X) for q in (0.1, 0.5, 0.9))
    return t.select("station", "untuk", "jawab", "n_jawab", "siang_ini", "akhir").with_columns(pl.Series("peluang", p), pl.Series("bawah", np.maximum(b - m["tambah"], 0)), pl.Series("tengah", s), pl.Series("atas", a + m["tambah"]),
        pl.Series("peringatan", p > 1 / (1 + BIAYA_LUPUT)))
if __name__ == "__main__":
    t = tabel(); mulai = pl.date(2016, 3, 1)
    m = latih(t.filter(pl.col("untuk") < mulai)); r = ramal(m, t.filter(pl.col("untuk") >= mulai))
    RUMAH.mkdir(exist_ok=True); joblib.dump(m, RUMAH / "model.joblib"); r.write_parquet(RUMAH / "ramalan.parquet")
    u = r.filter(pl.col("n_jawab") >= 8); y = (u["jawab"] > AMBANG).to_numpy(); p = u["peluang"].to_numpy()
    print(f"hari uji {u['untuk'].n_unique()}, baris uji {len(y)}, hari buruk {y.mean():.3f}, ambang peluang {1 / (1 + BIAYA_LUPUT):.2f}\n")
    print("aturan                           diperingati  tertangkap  presisi  biaya/100 hari")
    aturan = {"tidak pernah": y & False, "selalu": y | True, "kemarin siang di atas ambang": (u["siang_ini"] > AMBANG).fill_null(False).to_numpy(), "nilai terakhir di atas ambang": (u["akhir"] > AMBANG).fill_null(False).to_numpy(),
              "ramalan tengah di atas ambang": (u["tengah"] > AMBANG).to_numpy(), "peluang > 0,20": p > 0.2}
    for n, k in aturan.items():
        biaya = 100 * ((k & ~y).mean() + BIAYA_LUPUT * (~k & y).mean()); print(f"{n:<32} {k.mean():11.3f} {k[y].mean():11.3f} {(y[k].mean() if k.any() else np.nan):8.3f} {biaya:15.1f}")
    j, b, a = (u[c].to_numpy() for c in ("jawab", "bawah", "atas")); print(f"\nrentang 80%: cakupan {((j >= b) & (j <= a)).mean():.3f}, lebar tengah {np.median(a - b):.0f}")
    print("peluang yang diberikan   banyak   benar-benar buruk")
    for lo, hi in ((0, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 1.01)):
        k = (p >= lo) & (p < hi); print(f"{lo:.1f} sampai {min(hi, 1):.1f} {k.sum():17d} {y[k].mean():19.3f}")
