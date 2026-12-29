"""Uji beban: banyak pengguna memanggil layanan yang benar-benar berjalan."""
import http.client, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PORT, ISI = 8123, json.dumps({"usia_masuk": 20, "nilai_masuk": 130, "ambil_1": 6, "lulus_1": 4, "nilai_1": 12, "ambil_2": 6, "lulus_2": 3, "nilai_2": 11, "biaya_lunas": 1, "beasiswa": 0})
def pengguna(banyak):
    """Seorang pengguna mengirim permintaan berturut-turut lewat satu sambungan."""
    c, ms, gagal = http.client.HTTPConnection("127.0.0.1", PORT, timeout=30), [], 0
    for _ in range(banyak):
        t = time.perf_counter(); c.request("POST", "/ramal", ISI, {"Content-Type": "application/json"}); r = c.getresponse(); r.read()
        ms.append((time.perf_counter() - t) * 1000); gagal += r.status != 200
    return ms, gagal
if __name__ == "__main__":
    server = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "uvicorn", "k23_layanan:app", "--port", str(PORT), "--log-level", "warning"])
    try:
        for _ in range(60):
            try: pengguna(1); break
            except OSError: time.sleep(1)
        print("pengguna bersamaan   permintaan/detik   tengah (ms)   persentil 95 (ms)   gagal")
        for n in (1, 4, 16, 64):
            t = time.perf_counter()
            with ThreadPoolExecutor(n) as k: R = list(k.map(pengguna, [320 // n] * n))
            d = time.perf_counter() - t; ms = np.concatenate([r[0] for r in R]); print(f"{n:<20} {len(ms) / d:16.0f} {np.median(ms):13.0f} {np.quantile(ms, 0.95):19.0f} {sum(r[1] for r in R):7d}")
    finally:
        server.terminate()
