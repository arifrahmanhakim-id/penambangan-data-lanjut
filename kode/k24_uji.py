"""Uji menyeluruh: dari tabel mentah sampai jawaban aplikasi, lalu uji beban."""
import http.client, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import numpy as np
import polars as pl
from fastapi.testclient import TestClient
import joblib
from k24_aplikasi import AKHIR, AWAL, R, app
from k24_sistem import RUMAH, ramal, tabel

hasil = []
def periksa(nama, benar): hasil.append(benar); print(f"{'lolos' if benar else 'GAGAL'}  {nama}")
t = tabel(); m = joblib.load(RUMAH / "model.joblib"); c = TestClient(app)
s = t.filter(pl.col("untuk") == date(2016, 12, 20)); lama = ramal(m, s)
periksa("dua belas stasiun diramal setiap hari", R.group_by("untuk").len()["len"].min() == 12)
periksa("tidak ada fitur dari hari yang diramal", (t["hari"] < t["untuk"]).all())
rusak = s.with_columns(pl.lit(999.0).alias("jawab")); periksa("mengubah jawaban tidak mengubah ramalan", (ramal(m, rusak)["peluang"] == lama["peluang"]).all())
periksa("ramalan ulang sama dengan yang tersimpan", np.allclose(lama["peluang"], R.filter(pl.col("untuk") == date(2016, 12, 20))["peluang"]))
periksa("batas bawah tidak melebihi batas atas", (R["bawah"] <= R["atas"]).all())
kosong = s.with_columns(pl.lit(None, pl.Float64).alias("PM2.5_24"), pl.lit(None, pl.Float64).alias("ragam")); periksa("sensor kosong tetap menghasilkan peluang", ramal(m, kosong)["peluang"].is_finite().all())
periksa("tanggal tanpa data dijawab 404", c.get("/api/ramalan?untuk=2030-01-01").status_code == 404)
periksa("tanggal yang salah tulis dijawab 422", c.get("/api/ramalan?untuk=besok").status_code == 422)
periksa("data basi terdeteksi", c.get("/api/sehat?hari_ini=2017-03-05").json()["segar"] is False)
periksa("dasbor dapat dibuka", "Peringatan Dini" in c.get("/").text)
print(f"\n{sum(hasil)} dari {len(hasil)} pengujian lolos")
p = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "uvicorn", "k24_aplikasi:app", "--port", "8124", "--log-level", "error"])
def pakai(n):
    k, ms = http.client.HTTPConnection("127.0.0.1", 8124, timeout=30), []
    for _ in range(n):
        a = time.perf_counter(); k.request("GET", "/api/ramalan?untuk=2016-12-20"); r = k.getresponse(); r.read(); ms.append((time.perf_counter() - a) * 1000 if r.status == 200 else 1e9)
    return ms
try:
    for _ in range(60):
        try: pakai(1); break
        except OSError: time.sleep(1)
    print("\npengguna bersamaan   permintaan/detik   persentil 95 (ms)")
    for n in (1, 20, 100):
        a = time.perf_counter()
        with ThreadPoolExecutor(n) as e: ms = np.concatenate(list(e.map(pakai, [max(400 // n, 4)] * n)))
        print(f"{n:<20} {len(ms) / (time.perf_counter() - a):16.0f} {np.quantile(ms, 0.95):19.0f}")
finally:
    p.terminate()
