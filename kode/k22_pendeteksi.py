"""Tiga pendeteksi perubahan pada aliran galat yang saat berubahnya diketahui."""
import numpy as np
from river import drift

def aliran(benih, jenis, n=4000, ubah=2000):
    """Deret salah atau benar; peluang salahnya naik mendadak, perlahan, atau tetap."""
    p = np.full(n, 0.2)
    if jenis == "mendadak": p[ubah:] = 0.3
    if jenis == "perlahan": p[ubah:] = np.minimum(0.2 + np.arange(n - ubah) / 1000 * 0.1, 0.3)
    return (np.random.default_rng(benih).random(n) < p).astype(int)
class JendelaTetap:
    """Membandingkan 300 kejadian terakhir dengan 300 kejadian pertama."""
    def __init__(s): s.x, s.drift_detected = [], False
    def update(s, v):
        s.x.append(v)
        if len(s.x) >= 600 and len(s.x) % 50 == 0:
            a, b = np.mean(s.x[:300]), np.mean(s.x[-300:]); p = (a + b) / 2
            s.drift_detected = (b - a) / np.sqrt(2 * p * (1 - p) / 300) > 3
CARA = {"jendela tetap, z > 3": JendelaTetap, "Page-Hinkley": lambda: drift.PageHinkley(min_instances=300, delta=0.02, threshold=25), "ADWIN": lambda: drift.ADWIN(delta=0.002)}
if __name__ == "__main__":
    print("cara                    alarm palsu   mendadak         perlahan")
    print("                        per aliran    ketemu  jeda     ketemu  jeda")
    for nama, buat in CARA.items():
        r = []
        for jenis in ("tetap", "mendadak", "perlahan"):
            jeda, palsu = [], 0
            for b in range(100):
                m = buat()
                for i, v in enumerate(aliran(b, jenis)):
                    m.update(int(v))
                    if m.drift_detected:
                        if i < 2000 or jenis == "tetap": palsu += 1
                        else: jeda.append(i - 2000)
                        break
            r.append((palsu / 100, len(jeda) / 100, np.median(jeda) if jeda else np.nan))
        print(f"{nama:<23} {r[0][0]:11.2f} {r[1][1]:9.2f} {r[1][2]:5.0f} {r[2][1]:10.2f} {r[2][2]:5.0f}")
