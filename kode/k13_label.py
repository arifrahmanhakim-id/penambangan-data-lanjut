"""Label yang hemat dan bersih: memilih contoh, menemukan label keliru, dan mencari teks kembar."""
import hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import cross_val_predict
from bahasa import vektor
from data_ulasan import muat

latih, uji = muat("train"), muat("test")
A, B = vektor(latih["text"].to_list()), vektor(uji["text"].to_list())
y, u = latih["label"].to_numpy(), uji["label"].to_numpy()
model = lambda: LogisticRegression(C=30, max_iter=2000)
f1 = lambda m: f1_score(u, m.predict(B), average="macro")

def pilih(p, banyak):
    """Teks dengan selisih terkecil antara dua peluang tertinggi."""
    q = np.sort(p, 1)
    return np.argsort(q[:, -1] - q[:, -2])[:banyak]

print("teks berlabel        " + "".join(f"{n:8d}" for n in range(30, 211, 30)))
for cara in ("diundi", "paling ragu"):
    H = []
    for b in range(20):
        a = np.random.default_rng(b); punya = list(a.permutation(len(y))[:30]); h = []
        while True:
            m = model().fit(A[punya], y[punya]); h.append(f1(m))
            if len(punya) == 210: break
            sisa = np.setdiff1d(np.arange(len(y)), punya)
            baru = a.choice(len(sisa), 30, False) if cara == "diundi" else pilih(m.predict_proba(A[sisa]), 30)
            punya += list(sisa[baru])
        H.append(h)
    print(f"{cara:<21}" + "".join(f"{x:8.3f}" for x in np.mean(H, 0)))

a = np.random.default_rng(7); kelas = np.unique(y); rusak = a.choice(len(y), 50, False); kotor = y.copy()
for i in rusak: kotor[i] = a.choice(kelas[kelas != y[i]])
p = cross_val_predict(model(), A, kotor, cv=5, method="predict_proba")
curiga = np.argsort(p[np.arange(len(y)), np.searchsorted(kelas, kotor)])
print("\n50 dari 500 label sengaja dikelirukan\nteks yang diperiksa   label keliru ditemukan   bagian yang tepat")
for n in (25, 50, 100):
    k = np.isin(curiga[:n], rusak).sum(); print(f"{n:<19d} {k:24d} {k / n:19.2f}")
baik = kotor.copy(); baik[curiga[:100]] = y[curiga[:100]]
print(f"F1 makro: label keliru {f1(model().fit(A, kotor)):.3f}, 100 teratas diperbaiki {f1(model().fit(A, baik)):.3f}, label asli {f1(model().fit(A, y)):.3f}")

def sidik(teks, banyak=60):
    """Nilai terkecil dari setiap fungsi acak atas potongan tiga kata."""
    k = teks.lower().split(); S = {" ".join(k[i:i + 3]) for i in range(max(1, len(k) - 2))}
    h = np.array([int(hashlib.md5(s.encode()).hexdigest()[:8], 16) for s in S], dtype=np.uint64)
    return ((h[:, None] * KALI[:banyak] + TAMBAH[:banyak]) % 4294967311).min(0), S

KALI, TAMBAH = (a.integers(1, 2 ** 31, 60, dtype=np.uint64) for _ in range(2))
T = latih["text"].to_list() + uji["text"].to_list(); asal = a.choice(len(T), 100, False); n = len(T)
for i in asal:
    k = T[i].split(); del k[a.integers(len(k))]; T.append(" ".join(k))
H = [sidik(t) for t in T]; laci, calon = {}, set()
for i, (h, _) in enumerate(H):
    for b in range(20): laci.setdefault((b, *h[3 * b:3 * b + 3]), []).append(i)
for isi in laci.values(): calon |= {(i, j) for i in isi for j in isi if i < j}
J = lambda i, j: len(H[i][1] & H[j][1]) / len(H[i][1] | H[j][1])
sama = {c for c in calon if J(*c) >= 0.5}; nyata = {(int(i), n + k) for k, i in enumerate(asal)}
mungkin = {c for c in nyata if J(*c) >= 0.5}; m = len(T)
print(f"\nteks {m}, semua pasangan {m * (m - 1) // 2}, pasangan yang dibandingkan {len(calon)}")
print(f"salinan yang diubah satu kata: {len(nyata)}, serupa sedikitnya 0,5: {len(mungkin)}, ditemukan: {len(mungkin & sama)}")
print(f"pasangan serupa yang memang sudah ada di kumpulan data: {len({c for c in sama if c[1] < n})}")
