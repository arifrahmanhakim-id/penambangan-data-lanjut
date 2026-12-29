"""Membuat vektor kode diagnosis dari kode yang muncul bersama pada kunjungan yang sama."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from data_pasien import muat

_, _, _, d = muat()
K = d[["diag_1", "diag_2", "diag_3"]].astype("string").apply(lambda s: s.str.split(".").str[0])
hitung = K.stack().value_counts()
kode = hitung[hitung >= 100].index.tolist()
no = {k: i for i, k in enumerate(kode)}
baris, lajur = [], []
for r in K.itertuples(index=False):
    a = {no[k] for k in r if not pd.isna(k) and k in no}
    for i in a:
        for j in a - {i}:
            baris.append(i); lajur.append(j)
C = csr_matrix((np.ones(len(baris)), (baris, lajur)), shape=(len(kode),) * 2).toarray()
p = C / C.sum()
harap = p.sum(1, keepdims=True) * p.sum(0, keepdims=True)
with np.errstate(divide="ignore", invalid="ignore"):
    ppmi = np.nan_to_num(np.maximum(np.log2(p / harap), 0), posinf=0)
U, S, _ = svds(ppmi, k=20, random_state=7)
E = U * np.sqrt(S)
E /= np.linalg.norm(E, axis=1, keepdims=True)
print(f"kode {len(kode)}, pasangan {len(baris) // 2}, ukuran vektor {E.shape[1]}")
for k in ("428", "486", "574", "296"):
    s = E @ E[no[k]]
    dekat = [(kode[j], round(float(s[j]), 2)) for j in np.argsort(-s)[1:6]]
    print(k, " ".join(f"{a} ({b:.2f})" for a, b in dekat))
