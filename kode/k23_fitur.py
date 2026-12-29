"""Mengambil fitur menurut keadaan pada saat prediksi, dan akibatnya bila terlambat atau terlalu cepat"""
from datetime import datetime, timedelta
import numpy as np
import polars as pl
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from data_ritel import muat

n = pl.DataFrame({"pembeli": [1, 1, 1], "waktu": [datetime(2011, 1, 3), datetime(2011, 1, 20), datetime(2011, 2, 5)], "total": [40., 100., 190.]}); q = pl.DataFrame({"pembeli": [1, 1], "saat": [datetime(2011, 1, 10), datetime(2011, 2, 1)]})
print("contoh kecil, nilai yang berlaku saat itu", q.sort("saat").join_asof(n.sort("waktu"), left_on="saat", right_on="waktu", by="pembeli", check_sortedness=False)["total"].to_list(), "nilai terbaru", n["total"][-1])
nota = muat().group_by("nota", "pembeli").agg(pl.col("waktu").min(), pl.col("nilai").sum()).sort("waktu", "nota"); G = nota.with_columns(kali=pl.int_range(1, pl.len() + 1).over("pembeli"), total=pl.col("nilai").cum_sum().over("pembeli"))
def soal(saat):
    """Pembeli yang sudah dikenal pada saat itu, dan apakah belanja dalam 30 hari berikutnya."""
    lama = nota.filter(pl.col("waktu") < saat)["pembeli"].unique(maintain_order=True); beli = nota.filter((pl.col("waktu") >= saat) & (pl.col("waktu") < saat + timedelta(days=30)))["pembeli"].unique(maintain_order=True)
    return pl.DataFrame({"pembeli": lama}).with_columns(saat=pl.lit(saat), y=pl.col("pembeli").is_in(beli.to_list()))
def pada(S, geser):
    """Catatan terakhir sebelum saat prediksi yang digeser sekian hari."""
    us = pl.Datetime("us")
    if geser is None: acuan = pl.lit(datetime(2011, 12, 10))    # nilai terbaru
    else: acuan = pl.col("saat") + pl.duration(days=geser)
    kiri = S.with_columns(acuan=acuan.cast(us)).sort("acuan", maintain_order=True)
    kanan = G.with_columns(pl.col("waktu").cast(us))
    J = kiri.join_asof(kanan, left_on="acuan", right_on="waktu", by="pembeli",
                       strategy="backward", check_sortedness=False,
                       allow_exact_matches=False)
    jeda = pl.col("saat").cast(us) - pl.col("waktu")
    return J.with_columns(jeda=jeda.dt.total_days())
F = ["kali", "total", "nilai", "jeda"]; W = [datetime(2010, m, 1) for m in range(6, 13)] + [datetime(2011, m, 1) for m in range(1, 7)]; A = pl.concat([soal(w) for w in W]); B = pl.concat([soal(datetime(2011, m, 1)) for m in (8, 9, 10, 11)]); print(f"baris latih {len(A)}, baris uji {len(B)}, belanja lagi {B['y'].mean():.3f}\n")
def latih(J): return LGBMClassifier(n_estimators=150, learning_rate=.05, num_leaves=15, min_child_samples=100, random_state=7, n_jobs=2, verbose=-1).fit(J[F].to_numpy(), J["y"].to_numpy())
def ukur(m, J): p = m.predict_proba(J[F].to_numpy())[:, 1]; return roc_auc_score(J["y"], p), average_precision_score(J["y"], p), p.mean()
nyata = pada(B, 0); print("fitur saat dilatih                      AUC laboratorium        AUC dipakai      AP   rata-rata peluang")
for nama, g in (("menurut saat prediksi", 0), ("terlalu cepat 1 hari", 1), ("terlalu cepat 7 hari", 7), ("nilai terbaru di gudang", None)): m = latih(pada(A, g)); lab, dipakai = ukur(m, pada(B, g)), ukur(m, nyata); print(f"{nama:36s} {lab[0]:19.3f} {dipakai[0]:18.3f} {dipakai[1]:7.3f} {dipakai[2]:19.3f}")
m = latih(pada(A, 0)); print("\nmodel yang benar, tetapi fitur layanan terlambat diperbarui\nterlambat   AUC   rata-rata peluang   pembeli tanpa catatan")
for h in (0, 1, 7, 30): J = pada(B, -h); r = ukur(m, J); print(f"{h:4d} hari {r[0]:6.3f} {r[2]:15.3f} {J['kali'].is_null().mean():21.3f}")
def langsung(p, saat): x = [(w, v) for w, v in riwayat.get(p, []) if w < saat]; return (len(x), sum(v for _, v in x), x[-1][1], (saat - x[-1][0]).days)
riwayat = {}; [riwayat.setdefault(p, []).append((w, v)) for p, w, v in nota.select("pembeli", "waktu", "nilai").iter_rows()]; s = nyata.sample(2000, seed=7); L = np.array([langsung(p, w) for p, w in s.select("pembeli", "saat").iter_rows()], float); print("\npemeriksaan hitungan gudang terhadap hitungan layanan, 2.000 baris\n" + ", ".join(f"{k} berbeda {np.mean(np.abs(L[:, i] - s[k].to_numpy()) > 1e-6):.4f}" for i, k in enumerate(F)))
