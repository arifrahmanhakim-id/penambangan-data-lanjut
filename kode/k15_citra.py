"""Mengenali tutupan lahan dari citra satelit: ciri buatan tangan melawan model yang sudah terlatih."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from citra import DATA, muat, tepi, warna
X, y = muat(); acak = np.random.default_rng(7); BERKAS = DATA / "fitur_citra.npz"
def dino(X):
    import torch; from transformers import AutoModel
    torch.set_num_threads(4); m = AutoModel.from_pretrained("facebook/dinov2-small").eval(); r, s = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]; h = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            x = torch.tensor(X[i:i + 32]).permute(0, 3, 1, 2) / 255; h.append(m(torch.nn.functional.interpolate((x - r) / s, size=140, mode="bicubic")).pooler_output.numpy())
    return np.concatenate(h)
if not BERKAS.exists(): np.savez_compressed(BERKAS, F=dino(X))
W, T, D = np.array([warna(x) for x in X]), np.array([tepi(x) for x in X]), np.load(BERKAS)["F"]
uji = np.concatenate([acak.choice(np.flatnonzero(y == k), 100, replace=False) for k in np.unique(y)]); sisa = np.setdiff1d(np.arange(len(y)), uji)
F = {"piksel mentah": X[:, ::4, ::4].reshape(len(X), -1) / 255, "warna": W, "arah tepi": T, "warna + arah tepi": np.c_[W, T], "DINOv2": D}
LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
print(f"gambar {len(X)}, uji {len(uji)}\n\ngambar latih per jenis" + "".join(f"{n:>8d}" for n in (5, 20, 100, 200)))
for nama, f in F.items():
    h = []
    for n in (5, 20, 100, 200):
        r = [np.random.default_rng(b) for b in range(5 if n < 200 else 1)]; h.append(np.mean([(lambda i: LR().fit(f[i], y[i]).score(f[uji], y[uji]))(np.concatenate([a.choice(sisa[y[sisa] == k], n, replace=False) for k in np.unique(y)])) for a in r]))
    print(f"{nama:<22}" + "".join(f"{v:8.3f}" for v in h) + f"   ({f.shape[1]} angka)")
from collections import Counter
for nama in ("warna + arah tepi", "DINOv2"):
    f = F[nama]; q = LR().fit(f[sisa], y[sisa]).predict(f[uji]); print(f"\nkekeliruan tersering, {nama}")
    for (a, b), c in Counter((a, b) for a, b in zip(y[uji], q) if a != b).most_common(4): print(f"{a:<14} dikira {b:<14} {c:3d} dari 100")
print("\npencarian gambar serupa, bagian 5 tetangga terdekat yang sejenis")
for nama in ("piksel mentah", "warna + arah tepi", "DINOv2"):
    f = StandardScaler().fit_transform(F[nama]); f /= np.linalg.norm(f, axis=1, keepdims=True); i = NearestNeighbors(n_neighbors=6).fit(f).kneighbors(f[uji], return_distance=False)[:, 1:]; print(f"{nama:<22} {np.mean(y[i] == y[uji][:, None]):.3f}")
