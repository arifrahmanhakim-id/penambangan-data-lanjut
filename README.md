# Penambangan Data Lanjut

Kode, notebook, data, dan soal latihan untuk buku **Penambangan Data Lanjut, Konsep, Teknik Modern, dan Implementasi dengan Python** karya Dewi Marini Umi Atmaja.

| Folder | Isi |
|---|---|
| `kode/` | Program Python bernomor menurut bab, `hasil_*.txt` memuat keluarannya |
| `notebook/` | Notebook setiap bab |
| `data/` | Data percobaan |
| `soal/` | Soal latihan |
| `referensi/` | Daftar pustaka RIS dan IEEE |
| `Dockerfile`, `syarat.txt` | Resep kontainer layanan pada Bab 23 |

```bash
git clone https://github.com/arifrahmanhakim-id/penambangan-data-lanjut.git
cd penambangan-data-lanjut
pip install -r requirements.txt
```

Jalankan program dari folder `kode/`, misalnya `python k01_pembanding.py`. Data mentah (sekitar satu gigabita) dan model terlatih diunduh otomatis pada pemakaian pertama. Data yang sudah diringkas tersedia di `data/`. Sumber dan lisensi setiap data tercantum di Lampiran B buku.

Layanan pada Bab 23 dapat dijalankan di dalam kontainer. Perintah terakhir memeriksa jawabannya dari luar.

```bash
docker build -t peringatan .
docker run -d -p 8000:8000 peringatan
cd kode && python uji_kontainer.py
```
