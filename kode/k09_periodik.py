"""Selang antarpembelian, dan apakah keteraturannya membantu menebak kunjungan berikutnya."""
import numpy as np
import polars as pl
from data_ritel import muat

d = muat()
n = d.select("pembeli", pl.col("waktu").dt.date().alias("hari")).unique().sort("pembeli", "hari")
S = {p: np.diff(np.array(h, "datetime64[D]").astype(int)) for p, h in n.group_by("pembeli", maintain_order=True).agg("hari").iter_rows()}
S = {p: s for p, s in S.items() if len(s) >= 6}
cv = np.array([s.std(ddof=1) / s.mean() for s in S.values()])
print(f"pembeli dengan tujuh hari belanja atau lebih {len(S)}")
print(f"koefisien variasi: teratur (<0,5) {(cv < 0.5).mean():.3f}, sedang {((cv >= 0.5) & (cv < 1)).mean():.3f}, tidak teratur (>=1) {(cv >= 1).mean():.3f}")
a = np.random.default_rng(7)
acak = np.array([(e := a.exponential(1, len(s))).std(ddof=1) / e.mean() for s in S.values()])
print(f"pembanding, selang acak eksponensial: teratur {(acak < 0.5).mean():.3f}")
umum = np.median(np.concatenate([s[:-1] for s in S.values()]))
akhir = np.array([s[-1] for s in S.values()])
sendiri = np.array([np.median(s[:-1]) for s in S.values()])
cv0 = np.array([s[:-1].std(ddof=1) / s[:-1].mean() for s in S.values()])
print(f"\nselang umum {umum:.0f} hari")
print("menebak selang berikutnya, galat mutlak tengah (hari)")
print("pembeli                 banyak   selang umum   selang sendiri")
for nama, m in (("semua", cv0 > -1), ("teratur, cv < 0,5", cv0 < 0.5), ("cv 0,5 sampai 1", (cv0 >= 0.5) & (cv0 < 1)), ("cv 1 atau lebih", cv0 >= 1)):
    print(f"{nama:<22} {m.sum():7d} {np.median(np.abs(akhir[m] - umum)):13.1f} {np.median(np.abs(akhir[m] - sendiri[m])):16.1f}")
