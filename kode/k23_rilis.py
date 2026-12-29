"""Rilis bertahap: berapa lama kerusakan terlihat, dan berapa banyak orang yang terkena."""
import numpy as np
a = np.random.default_rng(7); HARIAN, LAMA, BARU, ULANG = 3000, .02, .04, 2000
def uji(bagian, baru, hari=14, batas=3.0):
    """Setiap hari angka gagal kelompok kecil dibandingkan dengan kelompok lama; berhenti bila z > batas."""
    n1, n0 = int(HARIAN * bagian), HARIAN - int(HARIAN * bagian); x1, x0 = a.binomial(n1, baru, (ULANG, hari)).cumsum(1), a.binomial(n0, LAMA, (ULANG, hari)).cumsum(1); N1, N0 = n1 * np.arange(1, hari + 1), n0 * np.arange(1, hari + 1)
    p = (x1 + x0) / (N1 + N0); z = (x1 / N1 - x0 / N0) / np.sqrt(p * (1 - p) * (1 / N1 + 1 / N0)); kena = z > batas; h = np.where(kena.any(1), kena.argmax(1) + 1, hari + 1); return h, x1[np.arange(ULANG), np.minimum(h, hari) - 1]
print("permintaan 3.000 per hari, kegagalan naik dari 2% menjadi 4%\nbagian versi baru   terdeteksi 14 hari   hari tengah   kegagalan tambahan   alarm palsu")
for b in (.01, .05, .10, .50):
    h, x = uji(b, BARU); g, _ = uji(b, LAMA); print(f"{b:17.2f} {(h <= 14).mean():20.2f} {np.median(h):13.0f} {(x * (1 - LAMA / BARU)).mean():20.0f} {(g <= 14).mean():13.3f}")
print("\nversi baru langsung untuk semua, dibandingkan dengan angka lama 2%"); x = a.binomial(HARIAN, BARU, ULANG); z = (x / HARIAN - LAMA) / np.sqrt(LAMA * (1 - LAMA) / HARIAN); print(f"terdeteksi hari pertama {(z > 3).mean():.2f}, kegagalan tambahan sehari {(x.mean() - HARIAN * LAMA):.0f}")
import json, joblib
from k23_latih import RUMAH, data
*_, U, yu, _ = data(); k = json.loads((RUMAH / "aktif.json").read_text(encoding="utf-8")); p = joblib.load(RUMAH / k["berkas"]).predict_proba(U)[:, 1]; q = joblib.load(RUMAH / "LightGBM_kecil.joblib").predict_proba(U)[:, 1]; t = np.quantile(p, .7), np.quantile(q, .7); A, B = p >= t[0], q >= t[1]
print(f"\nmodel bayangan pada {len(yu)} orang: keputusan sama {(A == B).mean():.3f}, berbeda {(A != B).sum()} orang\ndi antara yang berbeda, benar menurut model lama {(A == yu)[A != B].sum()}, menurut model baru {(B == yu)[A != B].sum()}")
