"""Pemuat EuroSAT (MIT) dan ciri gambar buatan tangan: warna dan arah tepi."""
import io, zipfile
from pathlib import Path
from urllib.request import urlretrieve
import numpy as np
from PIL import Image
DATA = Path(__file__).resolve().parents[1] / "data"; ARSIP = DATA / "unduhan" / "eurosat" / "eurosat.zip"      # EuroSAT_RGB.zip dari doi.org/10.5281/zenodo.7711810
ALAMAT = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
NAMA = dict(AnnualCrop="ladang", Forest="hutan", HerbaceousVegetation="padang", Highway="jalan raya", Industrial="pabrik", Pasture="rumput ternak", PermanentCrop="kebun", Residential="permukiman", River="sungai", SeaLake="laut/danau")
def muat(per=300, benih=7):
    if not ARSIP.exists():
        ARSIP.parent.mkdir(parents=True, exist_ok=True); urlretrieve(ALAMAT, ARSIP)
    z = zipfile.ZipFile(ARSIP); a = np.random.default_rng(benih); X, y = [], []
    for k in NAMA:
        n = sorted(f for f in z.namelist() if f.endswith(".jpg") and f.split("/")[-2] == k)
        for i in a.choice(len(n), per, replace=False): X.append(np.asarray(Image.open(io.BytesIO(z.read(n[i]))).convert("RGB"))); y.append(NAMA[k])
    return np.array(X), np.array(y)
def warna(x, kotak=8):
    """Histogram setiap saluran warna, 24 angka."""
    return np.concatenate([np.histogram(x[..., c], kotak, (0, 256))[0] for c in range(3)]) / x[..., 0].size
def tepi(x, sel=16, arah=8):
    """Histogram arah tepi pada petak 16 x 16, diberi bobot kekuatan tepi."""
    g = x.mean(2); dy, dx = np.gradient(g); k = np.hypot(dx, dy); s = (np.arctan2(dy, dx) % np.pi / np.pi * arah).astype(int) % arah
    h = np.array([np.bincount(s[i:i + sel, j:j + sel].ravel(), k[i:i + sel, j:j + sel].ravel(), arah) for i in range(0, 64, sel) for j in range(0, 64, sel)])
    return np.concatenate([(h / (np.linalg.norm(h, axis=1, keepdims=True) + 1)).ravel(), [k.mean() / 50, k.std() / 50]])
