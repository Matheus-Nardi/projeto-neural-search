"""Gera as figuras da análise exploratória em docs/figuras/ (PNG para documento).

Uso: .venv/bin/python scripts/figuras_exploracao.py
Lê a base completa com DuckDB (~1 min).
"""
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
OUT = ROOT / "docs" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)

# Split oficial (conferido em amazon-reviews-2023.github.io)
T1, T2 = 1628643414042, 1658002729837

# Estilo: uma série por gráfico, cor única, grade discreta
AZUL = "#2a78d6"
TEXTO = "#0b0b0b"
TEXTO_2 = "#52514e"
GRADE = "#e4e3df"
plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "figure.facecolor": "white",
    "axes.facecolor": "white", "axes.edgecolor": GRADE, "axes.labelcolor": TEXTO_2,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": TEXTO,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRADE, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": TEXTO_2, "ytick.color": TEXTO_2,
    "font.size": 10,
})
TAM = (7.0, 3.4)
fmt_pct = mtick.FuncFormatter(lambda v, _: f"{v:.0f}%")
fmt_br = lambda v, casas=1: f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def salvar(fig, nome, fonte="Fonte: Amazon Reviews 2023, Video Games (base completa)."):
    fig.text(0.01, 0.01, fonte, fontsize=7.5, color=TEXTO_2, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / nome, bbox_inches="tight")
    plt.close(fig)
    print("ok", OUT / nome)


con = duckdb.connect()
con.execute("SET memory_limit='3GB'")
con.execute(f"""
CREATE TABLE r AS
SELECT user_id, parent_asin, rating, timestamp AS t
FROM read_json('{RAW / "Video_Games.jsonl"}', format='newline_delimited',
     columns={{'user_id':'VARCHAR','parent_asin':'VARCHAR','rating':'DOUBLE','timestamp':'BIGINT'}})
""")
con.execute(f"""
CREATE TABLE m AS
SELECT parent_asin, categories
FROM read_json('{RAW / "meta_Video_Games.jsonl"}', format='newline_delimited',
     maximum_object_size=50000000,
     columns={{'parent_asin':'VARCHAR','categories':'VARCHAR[]'}})
""")
q = lambda s: con.sql(s).df()

# 1. Distribuição das notas
notas = q("SELECT rating::INT AS nota, 100.0 * count(*) / sum(count(*)) OVER () AS pct "
          "FROM r GROUP BY 1 ORDER BY 1")
fig, ax = plt.subplots(figsize=TAM)
bars = ax.bar(notas.nota.astype(str), notas.pct, color=AZUL, width=0.6)
ax.bar_label(bars, labels=[fmt_br(v) + "%" for v in notas.pct], padding=3, color=TEXTO, fontsize=9)
ax.set_title("Distribuição das notas")
ax.set_xlabel("Nota (estrelas)"); ax.set_ylabel("% das reviews")
ax.yaxis.set_major_formatter(fmt_pct); ax.set_ylim(0, 70)
salvar(fig, "01_notas.png")

# 2. Reviews por usuário (faixas)
pu = q("SELECT count(*) AS n FROM r GROUP BY user_id")
faixas = pd.cut(pu.n, [0, 1, 2, 4, 9, 19, 49, 10**6],
                labels=["1", "2", "3-4", "5-9", "10-19", "20-49", "50+"])
dist = faixas.value_counts(normalize=True).sort_index() * 100
fig, ax = plt.subplots(figsize=TAM)
bars = ax.bar(dist.index.astype(str), dist.values, color=AZUL, width=0.6)
ax.bar_label(bars, labels=[(fmt_br(v) + "%") if v >= 0.1 else "<0,1%" for v in dist.values],
             padding=3, color=TEXTO, fontsize=9)
ax.set_title("Usuários por quantidade de reviews escritas")
ax.set_xlabel("Reviews por usuário"); ax.set_ylabel("% dos usuários")
ax.yaxis.set_major_formatter(fmt_pct); ax.set_ylim(0, 82)
salvar(fig, "02_reviews_por_usuario.png")

# 3. Concentração da popularidade (curva acumulada)
pi = q("SELECT count(*) AS n FROM r GROUP BY parent_asin ORDER BY n DESC")
x = (pd.Series(range(1, len(pi) + 1)) / len(pi) * 100).values
y = (pi.n.cumsum() / pi.n.sum() * 100).values
fig, ax = plt.subplots(figsize=TAM)
ax.plot(x, y, color=AZUL, linewidth=2)
ax.plot([0, 100], [0, 100], color=TEXTO_2, linewidth=1, linestyle="--")
ax.text(62, 55, "distribuição uniforme", color=TEXTO_2, fontsize=8.5, rotation=0)
for p in (1, 10):
    yi = y[int(len(pi) * p / 100) - 1]
    ax.plot([p], [yi], "o", color=AZUL, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
    ax.annotate(f"top {p}% dos itens\n{fmt_br(yi)}% das reviews", (p, yi),
                xytext=(p + 3, yi - 8), color=TEXTO, fontsize=9, va="center")
ax.set_title("Concentração da popularidade dos itens")
ax.set_xlabel("% dos itens (do mais avaliado para o menos avaliado)")
ax.set_ylabel("% acumulado das reviews")
ax.xaxis.set_major_formatter(fmt_pct); ax.yaxis.set_major_formatter(fmt_pct)
ax.set_xlim(0, 100); ax.set_ylim(0, 102); ax.grid(axis="x", color=GRADE, linewidth=0.8)
salvar(fig, "03_concentracao_popularidade.png")

# 4. Reviews por mês com o split oficial
mes = q("SELECT date_trunc('month', make_timestamp(t * 1000))::DATE AS mes, count(*) AS n "
        "FROM r GROUP BY 1 ORDER BY 1")
mes["mes"] = pd.to_datetime(mes.mes)
mes = mes[(mes.mes >= pd.Timestamp("2005-01-01")) & (mes.mes < pd.Timestamp("2023-09-01"))]
t1, t2 = pd.to_datetime(T1, unit="ms"), pd.to_datetime(T2, unit="ms")
fig, ax = plt.subplots(figsize=TAM)
ax.axvspan(t1, t2, color="#f1f0ec", zorder=0)
ax.axvspan(t2, mes.mes.max() + pd.Timedelta(days=31), color="#e4e3df", zorder=0)
ax.plot(mes.mes, mes.n / 1000, color=AZUL, linewidth=1.6)
ymax = (mes.n / 1000).max() * 1.12
fim = mes.mes.max() + pd.Timedelta(days=31)
ax.text(pd.Timestamp("2013-01-01"), ymax * 0.93, "treino", color=TEXTO_2, fontsize=8.5)
for a, b, txt in ((t1, t2, "val."), (t2, fim, "teste")):
    ax.text(a + (b - a) / 2, ymax * 0.93, txt, color=TEXTO_2, fontsize=7.5, ha="center")
ax.set_ylim(0, ymax)
ax.set_title("Reviews por mês e divisão temporal oficial")
ax.set_ylabel("Reviews (mil)")
ax.xaxis.set_major_locator(plt.matplotlib.dates.YearLocator(2))
ax.xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
salvar(fig, "04_reviews_por_mes_split.png",
       fonte="Fonte: Amazon Reviews 2023, Video Games. A partir de 2005. "
             "Cortes: 11/08/2021 e 16/07/2022. Set/2023 omitido (mês incompleto).")

# 5. Composição do catálogo: reviews por tipo de item (último nível da categoria)
cat = q("""
SELECT coalesce(m.categories[-1], '(sem categoria)') AS tipo, count(*) / 1000.0 AS mil
FROM r JOIN m USING (parent_asin) GROUP BY 1 ORDER BY mil DESC LIMIT 10
""").iloc[::-1]
fig, ax = plt.subplots(figsize=(7.0, 3.8))
bars = ax.barh(cat.tipo, cat.mil, color=AZUL, height=0.6)
ax.bar_label(bars, labels=[fmt_br(v, 0) + " mil" for v in cat.mil], padding=3, color=TEXTO, fontsize=8.5)
ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRADE, linewidth=0.8)
ax.set_title("Reviews por tipo de item (10 maiores)")
ax.set_xlabel("Reviews (mil)"); ax.set_xlim(0, cat.mil.max() * 1.15)
ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: fmt_br(v, 0)))
salvar(fig, "05_reviews_por_tipo_item.png",
       fonte="Fonte: Amazon Reviews 2023, Video Games. Tipo = último nível do campo categories.")
