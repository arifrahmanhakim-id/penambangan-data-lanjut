"""Melatih vektor kata pada Wikipedia bahasa Indonesia dengan tiga cara: skip-gram, potongan kata, dan hitungan."""
import sys, time
from collections import Counter
import numpy as np
from gensim.models import FastText, Word2Vec
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import svds
from korpus import FOLDER, artikel, kalimat

K = [k for t in artikel(45000)["text"] for k in kalimat(t)]
print(f"kalimat {len(K)}, kata {sum(map(len, K))}", flush=True)
ATUR = dict(vector_size=100, window=5, min_count=20, sample=1e-4, negative=8, sg=1, epochs=3, workers=3, seed=7)
def simpan(nama, kata, V): np.savez_compressed(FOLDER.parents[1] / f"vektor_{nama}.npz", kata=np.array(kata), vektor=V.astype(np.float16))
t = time.time(); m = Word2Vec(K, **ATUR); simpan("skipgram", m.wv.index_to_key, m.wv.vectors); kata = m.wv.index_to_key
print(f"kosakata {len(kata)}\nskip-gram           {(time.time() - t) / 60:5.1f} menit", flush=True)
# Hitungan: tabel kemunculan bersama, PPMI, lalu SVD
t = time.time(); no = {w: i for i, w in enumerate(kata)}
s = np.concatenate([np.array([no.get(w, -1) for w in k] + [-1] * 5, np.int32) for k in K]); n = len(kata); C = 0
for g in range(1, 6):
    a, b = s[:-g], s[g:]; ada = (a >= 0) & (b >= 0); C = C + coo_matrix((np.full(ada.sum(), (6 - g) / 5, np.float32), (a[ada], b[ada])), (n, n)).tocsr()
C = (C + C.T).tocoo(); r = np.asarray(C.sum(1)).ravel(); q = r ** 0.75 / (r ** 0.75).sum()
v = np.log(C.data / (r[C.row] * q[C.col])); ada = v > 0
P = coo_matrix((v[ada], (C.row[ada], C.col[ada])), (n, n)).tocsr(); U, S, _ = svds(P.astype(float), 100, random_state=7); simpan("ppmi", kata, U * np.sqrt(S))
print(f"PPMI dan SVD        {(time.time() - t) / 60:5.1f} menit, sel terisi {P.nnz / n / n:.4f}", flush=True)
t = time.time(); f = FastText(K, **{**ATUR, "epochs": 2}, min_n=3, max_n=5, bucket=300000); f.save(str(FOLDER / "potongan.model")); simpan("potongan", f.wv.index_to_key, f.wv.vectors)
print(f"skip-gram potongan  {(time.time() - t) / 60:5.1f} menit", flush=True)
