"""Jaringan saling mengikuti di antara 37.700 pengembang GitHub (UCI, CC BY 4.0)."""
import io, urllib.request, zipfile
from pathlib import Path
import networkx as nx
import numpy as np
import pandas as pd
FOLDER = Path(__file__).resolve().parents[1] / "data" / "unduhan" / "github"
ALAMAT = "https://archive.ics.uci.edu/static/public/588/github+musae.zip"
def muat():
    """Graf tak berarah dan label setiap simpul (1 = pengembang pembelajaran mesin)."""
    if not (FOLDER / "musae_git_edges.csv").exists():
        FOLDER.mkdir(parents=True, exist_ok=True); z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(ALAMAT).read()))
        for i in z.infolist():
            if not i.is_dir(): (FOLDER / Path(i.filename).name).write_bytes(z.read(i))
    e = pd.read_csv(FOLDER / "musae_git_edges.csv"); t = pd.read_csv(FOLDER / "musae_git_target.csv", usecols=["id", "ml_target"])
    e = e[e.id_1 != e.id_2]; G = nx.Graph(); G.add_nodes_from(t.id); G.add_edges_from(e.to_numpy().tolist())
    return G, t.set_index("id").ml_target.sort_index().to_numpy()
