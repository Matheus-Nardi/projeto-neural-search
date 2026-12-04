"""Figura da seção 4: busca exata x aproximada (valores de artefatos/ann/ann_completo.csv, medidos por Italo)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11})
TINTA, CINZA, AZUL = "#1f2937", "#a3abb8", "#1f5fa8"
# nome, latência mediana (ms), ANN Recall@100 (%), Recall@100 de relevância (%)
DADOS = [("Busca exata", 15.9, 100, 62.3), ("HNSW", 0.69, 92.7, 61.9), ("IVF", 3.99, 94.3, 61.5), ("IVF-PQ", 0.71, 49.8, 55.0)]
PAINEIS = [(1, "Quanto demora?\n(tempo por busca)", 21, "{:.1f} ms"),
           (2, "Traz os mesmos jogos que\na exata? (ANN Recall@100)", 132, "{:.0f}%"),
           (3, "Acha o jogo certo?\n(Recall@100)", 83, "{:.1f}%")]
fig, eixos = plt.subplots(1, 3, figsize=(8.8, 2.7), sharey=True)
for ax, (col, titulo, maximo, fmt) in zip(eixos, PAINEIS):
    for y, d in enumerate(DADOS):
        destaque = d[0] == "HNSW"
        ax.barh(y, d[col], height=0.6, color=AZUL if destaque else CINZA)
        ax.text(d[col] + maximo * 0.02, y, fmt.format(d[col]).replace(".", ","), va="center", color=TINTA,
                weight="bold" if destaque else "normal")
    ax.set_title(titulo, loc="left", fontsize=10, weight="bold", color=TINTA)
    ax.set_xlim(0, maximo)
    ax.set_xticks([])
    ax.set_yticks(range(len(DADOS)), [d[0] for d in DADOS], color=TINTA)
    ax.tick_params(length=0)
    for lado in ("top", "right", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color("#c5cad3")
eixos[0].invert_yaxis()
eixos[0].get_yticklabels()[1].set_weight("bold")
fig.tight_layout(w_pad=1.5)
fig.savefig(Path(__file__).with_name("ann_resumo.png"), dpi=220)
