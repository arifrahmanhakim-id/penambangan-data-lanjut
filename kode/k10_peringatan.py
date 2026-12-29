"""Mengubah skor per lima menit menjadi peringatan yang jumlahnya sanggup ditangani."""
import sys
import numpy as np
from data_kompresor import GANGGUAN, bagi

w, X, label, latih, batas, uji, nama = bagi()
S = np.load("../data/skor_kompresor.npz")
s = S[sys.argv[1] if len(sys.argv) > 1 else "PCA_galat_susun_ulang"]
q = np.quantile(s[batas], 0.995)
JAM = np.timedelta64(1, "h")
def kejadian(tanda, jeda):
    """Menggabungkan tanda yang berdekatan menjadi satu kejadian."""
    t = w[tanda & uji]
    if not len(t):
        return []
    potong = np.flatnonzero(np.diff(t) > jeda * JAM) + 1
    return [(k[0], k[-1]) for k in np.split(t, potong)]
minggu = uji.sum() / (7 * 288)
print("aturan                             peringatan  palsu/minggu  gangguan  jeda (jam)")
for nama_, lama, jeda in (("setiap jendela di atas ambang", 1, 0), ("digabung bila berjarak < 6 jam", 1, 6),
                          ("bertahan 30 menit, digabung", 6, 6), ("bertahan 60 menit, digabung", 12, 6), ("bertahan 2 jam, digabung", 24, 6)):
    atas = (s > q).astype(int)
    jumlah = np.convolve(atas, np.ones(lama, int))[:len(atas)]
    K = kejadian(jumlah >= max(1, int(np.ceil(0.8 * lama))), jeda)
    kena = [[k for k in K if k[0] <= np.datetime64(b) and k[1] >= np.datetime64(a)] for a, b in GANGGUAN]
    palsu = [k for k in K if not any(k in g for g in kena)]
    telat = [max(0, (min(k[0] for k in g) - np.datetime64(a)) / JAM) for g, (a, b) in zip(kena, GANGGUAN) if g]
    print(f"{nama_:<34} {len(K):10d} {len(palsu) / minggu:13.1f} {len(telat):9d} {np.mean(telat) if telat else np.nan:11.1f}")
print("\nkuantil ambang   bagian tertangkap   gangguan   jendela palsu/minggu")
for k in (0.98, 0.99, 0.995, 0.999):
    atas = s > np.quantile(s[batas], k)
    print(f"{k:<14} {atas[label > 0].mean():19.3f} {sum(atas[label == i].any() for i in range(1, 5)):10d} {(atas & uji & (label == 0)).sum() / minggu:19.1f}")
