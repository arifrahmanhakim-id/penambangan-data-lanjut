"""Dari gelombang ke spektrum: jendela, ketelitian nada dan waktu, serta skala mel."""
import numpy as np
from suara import LAJU, ke_hertz, ke_mel, pita, spektrum
t = np.arange(LAJU) / LAJU; x = np.sin(2 * np.pi * 440 * t) + 0.5 * np.sin(2 * np.pi * 470 * t)
print("panjang jendela   jarak nada   nada yang terbaca")
for j in (256, 1024, 4096):
    P = spektrum(x, j, j // 2, 8192).mean(0); f = np.fft.rfftfreq(8192, 1 / LAJU); k = [i for i in range(1, len(P) - 1) if P[i] > P[i - 1] and P[i] > P[i + 1] and P[i] > 0.12 * P.max()]
    print(f"{j / LAJU * 1000:7.0f} milidetik {LAJU / j:8.1f} Hz   {', '.join(f'{f[i]:.0f} Hz' for i in k)}")
print("\nhertz    mel"); [print(f"{f:5d} {ke_mel(f):8.0f}") for f in (100, 200, 1000, 1100, 4000, 8000)]
B = pita(); c = ke_hertz(np.linspace(ke_mel(50), ke_mel(8000), 42)); print(f"\nlebar pita ke-1 {c[2] - c[0]:.0f} Hz, ke-20 {c[21] - c[19]:.0f} Hz, ke-40 {c[41] - c[39]:.0f} Hz")
print("\nnada 7000 Hz yang direkam pada laju 8000 Hz tanpa penyaring terbaca", end=" ")
s = np.sin(2 * np.pi * 7000 * np.arange(8000) / 8000); print(f"{np.abs(np.fft.rfft(s)).argmax()} Hz")
