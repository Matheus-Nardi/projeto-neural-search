"""Figura da seção 5: Recall@100 no teste, por 100 buscas (números de docs/notas/T11-teste.md)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11})
TINTA, CINZA, AZUL = "#1f2937", "#a3abb8", "#1f5fa8"
DADOS = [("Popularidade", 5, 0), ("Neural original", 33, 36), ("BM25", 40, 44),
         ("BM25 com todas as avaliações", 46, 41), ("Neural ajustado", 62, 63),
         ("Híbrido com popularidade", 64, 60)]
fig, eixos = plt.subplots(1, 2, figsize=(8.4, 3.5), sharey=True)
for ax, col, titulo in zip(eixos, (1, 2), ("Todas as buscas", "Só jogos novos (sem avaliação no treino)")):
    for y, d in enumerate(DADOS):
        destaque = d[0] == "Neural ajustado"
        ax.barh(y, d[col], height=0.6, color=AZUL if destaque else CINZA)
        ax.text(d[col] + 1.5, y, f"{d[col]}%", va="center", color=TINTA, weight="bold" if destaque else "normal")
    ax.set_title(titulo, loc="left", fontsize=10.5, weight="bold", color=TINTA)
    ax.set_xlim(0, 78)
    ax.set_xticks([])
    ax.set_yticks(range(len(DADOS)), [d[0] for d in DADOS], color=TINTA)
    ax.tick_params(length=0)
    ax.invert_yaxis() if col == 1 else None
    for lado in ("top", "right", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color("#c5cad3")
eixos[0].get_yticklabels()[4].set_weight("bold")
fig.suptitle("Porcentagem das buscas em que o jogo certo apareceu entre os 100 primeiros resultados",
             fontsize=11.5, color=TINTA, x=0.5)
fig.tight_layout(w_pad=2)
fig.savefig(Path(__file__).with_name("resultados_teste.png"), dpi=220)
