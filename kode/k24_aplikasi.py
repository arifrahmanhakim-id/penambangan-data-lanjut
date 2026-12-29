"""Aplikasi peringatan dini: dasbor, API, dan pemeriksaan kesegaran data."""
import json
from datetime import date, timedelta
import polars as pl
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from k24_sistem import AMBANG, RUMAH

app = FastAPI(title="Peringatan dini kualitas udara")
R = pl.read_parquet(RUMAH / "ramalan.parquet").sort("untuk", "station")
STASIUN, AWAL, AKHIR = sorted(R["station"].unique()), R["untuk"].min(), R["untuk"].max()

@app.get("/api/ramalan")
def ramalan(untuk: date = Query(AKHIR)):
    """Ramalan semua stasiun untuk satu hari; menolak tanggal tanpa data."""
    d = R.filter(pl.col("untuk") == untuk)
    if d.is_empty():
        raise HTTPException(404, f"Tidak ada ramalan untuk {untuk}. Pilih {AWAL} sampai {AKHIR}.")
    return {"untuk": untuk, "ambang": AMBANG, "stasiun": d.select("station", pl.col("peluang").round(3), pl.col("bawah", "tengah", "atas").round(1), "peringatan").to_dicts()}

@app.get("/api/sehat")
def sehat(hari_ini: date = Query(AKHIR)):
    """Data dianggap basi bila ramalan terakhir lebih tua dari satu hari."""
    return {"ramalan_terakhir": AKHIR, "segar": hari_ini - AKHIR <= timedelta(days=1), "stasiun": len(STASIUN)}

HALAMAN = """<!doctype html><html lang="id"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Peringatan Dini Kualitas Udara</title><style>
body{font:15px/1.5 'Segoe UI',sans-serif;margin:0;color:#2b2b2e;background:#f4f3f3}header{background:#7a1c2b;color:#fff;padding:18px 28px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px}
h1{font-size:21px;margin:0}main{max-width:1040px;margin:22px auto;padding:0 18px}.kotak{background:#fff;border:1px solid #dddadb;border-radius:8px;padding:16px 20px;margin-bottom:16px}
.inti{font-size:22px;font-weight:600}.sub{color:#66666b}table{width:100%;border-collapse:collapse}th{text-align:left;color:#66666b;font-weight:600;font-size:13px}td,th{padding:6px 8px;border-bottom:1px solid #eceaea}
.p{background:#7a1c2b;color:#fff;border-radius:4px;padding:2px 8px}.a{background:#e6e4e5;border-radius:4px;padding:2px 8px}input{font:inherit;padding:4px 8px;border:0;border-radius:4px}svg{display:block;width:100%;height:22px}</style>
<header><h1>Peringatan Dini Kualitas Udara</h1><label>Untuk hari <input type="date" id="t" min="@AWAL" max="@AKHIR" value="@AKHIR"></label></header>
<main><div class="kotak"><div class="inti" id="inti"></div><div class="sub" id="sub"></div></div><div class="kotak"><table><thead><tr><th>Stasiun<th>Saran<th>Peluang buruk<th style="width:46%">PM2,5 siang hari, rentang 80% (garis: ambang @AMBANG)</tr></thead><tbody id="isi"></tbody></table></div></main>
<script>const $=i=>document.getElementById(i),koma=(x,n)=>x.toFixed(n).replace('.',',');async function muat(){const r=await fetch('/api/ramalan?untuk='+$('t').value),d=await r.json();
if(!r.ok){$('inti').textContent=d.detail;$('sub').textContent='';$('isi').innerHTML='';return}const s=d.stasiun.sort((a,b)=>b.peluang-a.peluang),n=s.filter(x=>x.peringatan).length,m=Math.max(150,...s.map(x=>x.atas)),x=v=>100*v/m;
$('inti').textContent=n?`${n} dari ${s.length} stasiun perlu peringatan`:'Tidak ada stasiun yang perlu peringatan';$('sub').textContent='Perhitungan memakai data sampai pukul 23.00 hari sebelumnya. Keputusan akhir tetap pada petugas.';
$('isi').innerHTML=s.map(k=>`<tr><td>${k.station}<td><span class="${k.peringatan?'p':'a'}">${k.peringatan?'Pindahkan ke dalam':'Tetap di luar'}</span><td>${koma(100*k.peluang,0)}%<td><svg viewBox="0 0 100 22" preserveAspectRatio="none"><rect x="${x(k.bawah)}" y="7" width="${x(k.atas-k.bawah)}" height="8" fill="#d3a9b0"/><rect x="${x(k.tengah)-.4}" y="4" width=".8" height="14" fill="#7a1c2b"/><rect x="${x(d.ambang)}" y="0" width=".25" height="22" fill="#55555a"/></svg></tr>`).join('')}
const q=new URLSearchParams(location.search).get('untuk');if(q)$('t').value=q;$('t').onchange=muat;muat()</script></html>"""
@app.get("/", response_class=HTMLResponse)
def dasbor():
    return HALAMAN.replace("@AWAL", str(AWAL)).replace("@AKHIR", str(AKHIR)).replace("@AMBANG", str(AMBANG))
