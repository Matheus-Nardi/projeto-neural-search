"""Figura da seção 6: Recall@100 na validação por palavras em comum (números de docs/diario-exploracao.md, 01/12)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 11})
TINTA, CINZA, AZUL = "#1f2937", "#a3abb8", "#1f5fa8"
METODOS = ["BM25", "Neural original", "Neural ajustado"]
GRUPOS = [("Nenhuma palavra\nem comum", "1.625 buscas", (0, 2, 22)),
          ("Só palavras frequentes\nem comum", "6.583 buscas", (8, 10, 45)),
          ("3 ou mais palavras raras\nem comum", "1.245 buscas", (98, 87, 99))]
fig, eixos = plt.subplots(1, 3, figsize=(8.4, 3.0), sharey=True)
for ax, (titulo, n, valores) in zip(eixos, GRUPOS):
    for y, (m, x) in enumerate(zip(METODOS, valores)):
        destaque = m == "Neural ajustado"
        ax.barh(y, x, height=0.6, color=AZUL if destaque else CINZA)
        ax.text(x + 2, y, f"{x}%", va="center", color=TINTA, weight="bold" if destaque else "normal")
    ax.set_title(titulo, loc="left", fontsize=10.5, weight="bold", color=TINTA)
    ax.set_xlabel(n, loc="left", fontsize=9.5, color="#4b5563")
    ax.set_xlim(0, 122)
    ax.set_xticks([])
    ax.set_yticks(range(3), METODOS, color=TINTA)
    ax.tick_params(length=0)
    for lado in ("top", "right", "bottom"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_color("#c5cad3")
eixos[0].invert_yaxis()
eixos[0].get_yticklabels()[2].set_weight("bold")
fig.suptitle("Porcentagem das buscas em que o jogo certo apareceu entre os 100 primeiros resultados",
             fontsize=11.5, color=TINTA, x=0.5)
fig.tight_layout(w_pad=1.5)
fig.savefig(Path(__file__).with_name("palavras_em_comum.png"), dpi=220)
