"""Gera docs/notas/I03.md a partir de artefatos/variacoes/rodadas.csv (números) e das leituras abaixo (texto)."""
import json
from pathlib import Path

import pandas as pd

from src import config

LEITURA = {
 "P0": "Piso: ignora a consulta e mostra os mesmos 100 jogos a todos.",
 "P1": "Quase triplica o Recall@100: o que vende no fim do treino continua vendendo logo depois.",
 "P2": "Perde em Recall@100 para 30 dias e empata em NDCG@10.", "P3": "A janela maior volta a misturar jogos antigos.",
 "P4": "Idem, pior.", "P5": "Melhor popularidade em Recall@100 (meia-vida de 15 dias), mas os 30 dias têm NDCG@10 maior. Nenhuma acha jogo novo.",
 "T0": "Reproduz o oficial (0,3600 / 0,0991).", "T1": "Reproduz a T15b. Ganha nos conhecidos, perde um pouco nos novos.",
 "T2": "A grade devolve o ajuste oficial: nada a ganhar.", "T3": "Mais reviews, mais ganho nos conhecidos (0,330 → 0,524) e mais perda nos novos (0,412 → 0,367).",
 "T4": "A grade devolve o ajuste oficial.", "T5": "Popularidade ajuda nos conhecidos e prejudica os novos; `alfa` na borda.",
 "T6": "Melhor TF-IDF.",
 "B0": "Sem ajuste, o BM25 perde do TF-IDF e do BGE-M3 base.", "B1": "Reproduz o oficial (0,3808 / 0,1315). Ajustar o BM25 rendeu +0,118.",
 "B2": "Sem efeito (IC inclui zero).", "B3": "Ganho pequeno; nomes compostos passam a contar.",
 "B4": "É o 'fine-tuning' do BM25: +0,024, nos conhecidos e nos novos. Único reforço léxico, com a B3, que também ajuda os novos.",
 "B5": "Troca jogos novos por conhecidos; `alfa` na borda.", "B6": "Reproduz a T15b (0,4490 / 0,1658).",
 "B7": "Reajustar não muda nada (IC inclui zero).", "B8": "Separar os campos piora.",
 "B9": "Com as mesmas reviews que a F usou, +0,029 sobre as 10 reviews. É a comparação mais justa em informação.",
 "B10": "Todas as reviews com os parâmetros oficiais: sobe nos conhecidos, despenca nos novos (0,411 → 0,310).",
 "B11": "O reajuste devolve os novos (0,310 → 0,387). Melhor BM25 só com texto.", "B12": "Tirar as notas 1 a 3 perde um pouco no geral e ajuda os novos.",
 "B13": "Separar os campos piora de novo.", "B14": "Recall@100 igual; melhora os novos e piora os conhecidos.",
 "B15": "Popularidade rende +0,035 no geral e tira 0,032 dos novos.", "B16": "Melhor BM25 de todos.",
 "N0": "Genérico, perde do BM25 ajustado.", "N1": "Reviews não ajudam o modelo sem ajuste e derrubam os novos (0,294 → 0,177).",
 "N2": "Grande ganho aparente, todo nos conhecidos; `alfa` na borda.",
 "FT-A": "O maior salto do projeto: +0,218.", "FT-T1": "Sem diferença clara em Recall@100.", "FT-T3": "Piora um pouco: descartada.",
 "FT-T2": "Os negativos difíceis rendem mais no NDCG@10 (+0,022).", "FT-T4": "Ganho claro.", "FT-T5": "Piora: menos passos de treino com o mesmo dado. Descartada.",
 "FT-T6": "Ganho claro.", "FT-F": "Mais dados: +0,044, quase todo nos conhecidos.", "FT-F2": "Pequeno, mas o IC pareado fica acima de zero.",
 "N3": "Recall@100 igual e NDCG@10 um pouco menor: o modelo já aprendeu o que as reviews diriam.", "N4": "Dobrar o limite de tokens não muda nada.",
 "N5": "Sem ganho (NDCG@10 cai 0,009).", "N6": "Melhor modelo único em Recall@100 e NDCG@10, mas perde 0,039 nos jogos novos.", "N7": "Um pouco abaixo da N6; `alfa` e `dias` na borda.",
 "N8": "Ganha em novos e conhecidos, sem usar popularidade. Custa o dobro de vetores.", "N9": "",
 "H1": "Ganho pequeno sobre o BM25.", "H2": "Idem.", "H3": "Não muda o Recall@100; o BM25 oficial quase não acrescenta à F2.", "H4": "Pequeno ganho; perde um pouco nos novos.",
 "H5": "A popularidade entra pelo BM25: ganha 0,024 perdendo só 0,006 nos novos.", "H6": "Recall@100 igual; N8 faz o mesmo melhor.", "H7": "Melhor resultado sem popularidade.",
 "H8": "Maior Recall@100 de todos; empata com a N6 no NDCG@10.",
}

d = pd.read_csv(config.ARTEFATOS / "variacoes" / "rodadas.csv", keep_default_na=False, na_values=[""])
n = lambda x, c=3: f"{x:.{c}f}".replace(".", ",")                                  # noqa: E731
s = lambda x: f"{x:+.3f}".replace(".", ",").replace("-", "−")                      # noqa: E731


def dif(r, ref, m):
    if pd.isna(r.get(f"dif_{ref}_{m}")):
        return "—"
    return f"{s(r[f'dif_{ref}_{m}'])} [{s(r[f'dif_{ref}_{m}_inf'])}; {s(r[f'dif_{ref}_{m}_sup'])}]"


def esc(r):
    e = json.loads(r["escolhido"])
    if not e:
        return "—"
    t = ", ".join(f"{k} {str(v).replace('.', ',')}" for k, v in e.items())
    if r["n_combinacoes"] > 1:
        t += f" ({r['n_combinacoes']} testadas" + (f"; borda: {r['na_borda']}" if isinstance(r["na_borda"], str) else "") + ")"
    return t


out = []
for fam, g in d.groupby("familia", sort=False):
    out += [f"### {fam}", "", "| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |", "|---|---|---|---|---|---|"]
    out += [f"| {r.id} | {r.nome} | {r.pai if isinstance(r.pai, str) else 'início'} | {r.muda} | {r.texto_jogo} | {esc(r)} |" for _, r in g.iterrows()]
    out += ["", "| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |",
            "|---|" + "---:|" * 12 + "---|"]
    out += [f"| {r.id} | {n(r['recall@10'])} | {n(r['recall@100'])} | {n(r['ndcg@10'])} | {n(r['mrr@10'])} | {n(r['recall@100_novo'])} | "
            f"{n(r['recall@100_conhecido'])} | {n(r['recall@100_proj_teste'])} | {n(r['cobertura@10'])} | {n(r['diversidade@10'])} | "
            f"{n(r['novidade@10'], 2)} | {dif(r, 'pai', 'recall@100')} | {dif(r, 'pai', 'ndcg@10')} | {LEITURA.get(r.id, '')} |" for _, r in g.iterrows()]
    out.append("")
(Path(__file__).resolve().parents[1] / "docs" / "notas" / "I03-rodadas.md").write_text(
    "# I03 — Descrição e resultado de cada rodada (gerado por `python -m scripts.gerar_nota_variacoes`)\n\n"
    "Validação, 14.595 consultas. Como ler e as conclusões: `I03.md`. R@K = Recall@K; Δ = diferença pareada contra a rodada pai.\n\n" + "\n".join(out))
print(len(d), "rodadas")
