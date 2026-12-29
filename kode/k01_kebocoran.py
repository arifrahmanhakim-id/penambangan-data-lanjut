"""Akibat satu kolom yang berasal dari masa sesudah prediksi."""
from sklearn.metrics import roc_auc_score
from data_pasien import bagi_pasien, model, muat

X, y, pasien, d = muat()
latih, _, uji = bagi_pasien(X, y, pasien)
# banyaknya kunjungan pasien yang sama SESUDAH kunjungan ini, belum diketahui saat prediksi
urut = d.sort_values("encounter_id")
sesudah = urut.groupby("patient_nbr").cumcount(ascending=False).reindex(d.index)
bocor = X.assign(kunjungan_berikutnya=sesudah)
print("kolom yang dipakai              ROC-AUC")
for nama, data in (("diketahui saat pasien pulang", X), ("ditambah kunjungan berikutnya", bocor)):
    p = model().fit(data.iloc[latih], y.iloc[latih]).predict_proba(data.iloc[uji])[:, 1]
    print(f"{nama:<31} {roc_auc_score(y.iloc[uji], p):7.3f}")
