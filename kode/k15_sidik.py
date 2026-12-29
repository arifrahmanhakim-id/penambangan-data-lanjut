"""Sidik gambar untuk menemukan salinan yang sudah dimampatkan, digelapkan, atau dipotong"""
import io
import numpy as np
from PIL import Image, ImageEnhance
from scipy.fft import dctn
from citra import muat

def abu(im, n): return np.asarray(im.convert("L").resize(n, Image.Resampling.LANCZOS), float)
def rata(im): x = abu(im, (8, 8)); return (x > x.mean()).ravel()
def beda(im): x = abu(im, (9, 8)); return (x[:, 1:] > x[:, :-1]).ravel()
def frekuensi(im):
    """Tanda 64 koefisien kosinus terendah, tanpa rata-rata terang."""
    c = dctn(abu(im, (32, 32)), norm="ortho")[:8, :8].ravel()
    return c > np.median(c[1:])
SIDIK = {"rata-rata": rata, "beda tetangga": beda, "frekuensi": frekuensi}
x = np.array([[9, 7, 8], [3, 5, 4]]); print("contoh kecil, bit beda tetangga", (x[:, 1:] > x[:, :-1]).astype(int).ravel())

X, y = muat(300); G = [Image.fromarray(x) for x in X]; a = np.random.default_rng(7); uji = a.choice(len(G), 300, replace=False)
def mampat(im, q): b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0); return Image.open(b).convert("RGB")
def derau(im): z = np.asarray(im, float); return Image.fromarray((z + a.normal(0, 8, z.shape)).clip(0, 255).astype(np.uint8))
UBAH = {"dimampatkan, mutu 30": lambda i: mampat(i, 30), "digelapkan 30%": lambda i: ImageEnhance.Brightness(i).enhance(.7), "diperkecil separuh": lambda i: i.resize((32, 32)), "diberi derau": derau,
        "tepi dipotong 5%": lambda i: i.crop((3, 3, 61, 61)), "diputar 90 derajat": lambda i: i.rotate(90), "dicerminkan": lambda i: i.transpose(Image.Transpose.FLIP_LEFT_RIGHT)}
print(f"\ngambar {len(G)}, disalin dan diubah {len(uji)}\njarak tengah ke gambar asli (dari 64 bit) dan bagian salinan yang ditemukan pada urutan pertama")
print("perubahan               " + "".join(f"{k:>18s}" for k in SIDIK)); S = {k: np.array([f(g) for g in G]) for k, f in SIDIK.items()}; simpan = {}
for nama, u in UBAH.items():
    baris = f"{nama:24s}"
    for k, f in SIDIK.items():
        b = np.array([f(u(G[i])) for i in uji]); J = (b[:, None] != S[k][None]).sum(2); asli = J[np.arange(len(uji)), uji]; kalah = (J < asli[:, None]).sum(1) + ((J == asli[:, None]).sum(1) - 1); simpan[nama, k] = asli; baris += f"{np.median(asli):10.0f} {np.mean(kalah == 0):7.3f}"
    print(baris)
k = "frekuensi"; i, j = np.triu_indices(len(G), 1); J = np.concatenate([(S[k][p] != S[k][p + 1:]).sum(1) for p in range(len(G) - 1)]); print(f"\npasangan gambar berbeda {len(J):,}, jarak tengah {np.median(J):.0f}")
print("ambang jarak   pasangan berbeda yang dianggap sama   mampat   gelap   potong tepi")
for t in (2, 6, 10, 14): print(f"{t:12d} {(J <= t).sum():10d} {(J <= t).mean():20.6f} " + " ".join(f"{(simpan[n, k] <= t).mean():11.3f}" for n in ("dimampatkan, mutu 30", "digelapkan 30%", "tepi dipotong 5%")))
kena = np.flatnonzero(J <= 14); n, c = np.unique(np.concatenate([y[i[kena]], y[j[kena]]]), return_counts=True); print("jenis lahan pada pasangan keliru berjarak 14 atau kurang:", ", ".join(f"{n[q]} {c[q]}" for q in np.argsort(-c)[:3]))
