"""Lima pendeteksi yang dilatih dari masa normal, diuji pada empat gangguan nyata."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from data_kompresor import bagi

w, X, label, latih, batas, uji, nama = bagi()
print(f"jendela latih {latih.sum()}, penentu ambang {batas.sum()}, uji {uji.sum()}")
print(f"jendela di dalam gangguan {(label > 0).sum()}, bagian dari masa uji {(label[uji] > 0).mean():.3f}")
Z = (X - X[latih].mean(0)) / (X[latih].std(0) + 1e-6)
Z = Z.clip(-20, 20)
med = np.median(X[latih], 0); mad = np.median(np.abs(X[latih] - med), 0) * 1.4826
S = {"skor z terbesar": np.abs(Z).max(1)}
pca = PCA(0.9).fit(Z[latih])
S["PCA, galat susun ulang"] = ((Z - pca.inverse_transform(pca.transform(Z))) ** 2).mean(1)
S["Isolation Forest"] = -IsolationForest(n_estimators=300, random_state=7, n_jobs=4).fit(Z[latih]).score_samples(Z)
S["LOF"] = -LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=4).fit(Z[latih]).score_samples(Z)
ae = MLPRegressor(hidden_layer_sizes=(12, 4, 12), activation="tanh", early_stopping=True, max_iter=100, random_state=7).fit(Z[latih], Z[latih])
S["autoencoder"] = ((Z - ae.predict(Z)) ** 2).mean(1)
minggu = (uji & (label == 0)).sum() / (7 * 288)
print(f"minggu normal pada masa uji {minggu:.1f}, komponen PCA {pca.n_components_}")
print("\npendeteksi               ROC-AUC     AP   gangguan   bagian      alarm palsu")
print("                                          terdeteksi  tertangkap  per minggu")
for n, s in S.items():
    q = np.quantile(s[batas], 0.995)
    alarm = s > q
    print(f"{n:<24} {roc_auc_score(label[uji] > 0, s[uji]):6.3f} {average_precision_score(label[uji] > 0, s[uji]):7.3f}"
          f" {sum(alarm[label == i].any() for i in range(1, 5)):8d} {alarm[label > 0].mean():13.3f} {(alarm & uji & (label == 0)).sum() / minggu:12.1f}", flush=True)
np.savez_compressed("../data/skor_kompresor.npz", **{k.replace(" ", "_").replace(",", ""): v for k, v in S.items()})
i = label > 0
for g in range(1, 5):
    r = np.abs(Z[label == g]).mean(0); t = np.argsort(-r)[:3]
    print(f"gangguan {g}: {(label == g).sum()} jendela, " + ", ".join(f"{nama[j]} ({r[j]:.1f})" for j in t))
