# 5 Resultados pela matriz de avaliação: recuperação, ranking e qualidade da lista

> **Status:** aprovada por Matheus e aplicada no Google Docs em 03/12, com o Apêndice A (Figura 8 a inserir). Rascunho longo de Italo: `git show 47242b0:docs/relatorio/05-resultados.md`.
> **Origem dos números:** `docs/notas/T11-teste.md` e `docs/notas/I03-rodadas.md`; cobertura, diversidade, novidade e intervalos do NDCG@10 vêm do rascunho de Italo. Popularidade, TF-IDF e BM25 foram recalculados aqui e conferem.
> **Numeração:** provisória. Figura: `docs/figuras/relatorio/resultados_teste.png`.

Esta seção responde se a busca neural recupera itens mais relevantes do que as alternativas simples. Os métodos foram fixados antes do teste, medido uma única vez nas 12.085 consultas, com busca exata. O texto traz apenas os resultados principais; as tabelas completas estão no Apêndice A.

## 5.1 O jogo correto é encontrado?

A Figura 8 mostra a porcentagem das buscas em que o jogo correto aparece entre os 100 primeiros resultados (Recall@100). Jogos novos são os que não têm avaliação no treino e respondem por metade do teste.

**Figura 8** — Porcentagem das buscas do teste em que o jogo correto aparece entre os 100 primeiros resultados, por método

![Recall@100 no teste.](../figuras/relatorio/resultados_teste.png)

Fonte: elaborado pelos autores.

A figura permite três conclusões:

a) **o ajuste faz a diferença:** o modelo neural original perde para o BM25; ajustado com avaliações do treino, passa à frente com folga;

b) **a vantagem não vem só do acesso às avaliações:** mesmo pesquisando todas as avaliações do treino, o BM25 continua bem abaixo; e

c) **o ganho vale para jogos novos:** o neural ajustado mantém o desempenho, enquanto o híbrido com popularidade, o primeiro no geral, fica atrás dele.

## 5.2 A lista é bem ordenada e variada?

Encontrar o jogo não basta: ele precisa aparecer no alto, e o método não deve sugerir sempre os mesmos itens. A Tabela 3 reúne uma medida para cada dimensão da matriz de avaliação.

**Tabela 3** — Matriz de avaliação resumida no teste, de 0 a 1

| Dimensão e medida | Popularidade | BM25 | Neural original | Neural ajustado |
|---|---:|---:|---:|---:|
| Recuperação: encontra o jogo? (Recall@100) | 0,055 | 0,396 | 0,329 | **0,620** |
| Ranking: ele aparece no alto? (NDCG@10) | 0,008 | 0,140 | 0,134 | **0,287** |
| Qualidade da lista: quanto do catálogo é sugerido? (Cobertura@10) | 0,000 | **0,510** | 0,329 | 0,445 |

Fonte: elaborado pelos autores.

O neural ajustado tem o dobro do NDCG@10 do BM25. Em troca, sugere uma parte um pouco menor do catálogo e jogos um pouco mais populares. É um custo moderado diante do ganho de relevância.

Os híbridos encontram alguns jogos a mais, mas ordenam pior os 10 primeiros. Na validação, eles também venciam em ordenação, vantagem que o teste não confirmou. Por isso, recomenda-se o **neural ajustado sozinho**.

## 5.3 Resposta à primeira pergunta

A busca neural recupera itens mais relevantes do que as alternativas simples, **desde que ajustada ao domínio**. A seção 6 analisa a origem desse ganho, e a seção 7 mostra que a diferença para o BM25 é maior que a esperada pelo acaso.

# Apêndice A – Resultados completos do teste

**Quadro 8** — Matriz de avaliação: o que cada medida verifica nas listas devolvidas

| Dimensão | Medida | O que verifica |
|---|---|---|
| Recuperação | Recall@100 | proporção das consultas em que o jogo correto está entre os 100 primeiros |
| Ranking | NDCG@10 e MRR@10 | quão no alto o jogo correto aparece entre os 10 primeiros: 1 na primeira posição, 0 fora da lista |
| Qualidade da lista | Cobertura@10 | parte do catálogo que aparece em ao menos uma lista |
| Qualidade da lista | Diversidade@10 | quanto os textos dos jogos de uma mesma lista diferem entre si |
| Qualidade da lista | Novidade@10 | quão pouco populares no treino são os jogos sugeridos, em bits |

Fonte: elaborado pelos autores.

**Tabela 6** — Recuperação e ranking no teste (12.085 consultas), com o Recall@100 separado entre jogos novos e conhecidos

| Método | Recall@100 | NDCG@10 | MRR@10 | Recall@100, novos | Recall@100, conhecidos |
|---|---:|---:|---:|---:|---:|
| Popularidade | 0,055 | 0,008 | 0,005 | 0,000 | 0,115 |
| TF-IDF | 0,361 | 0,108 | 0,086 | 0,398 | 0,321 |
| BM25 | 0,396 | 0,140 | 0,115 | 0,445 | 0,343 |
| BM25 com avaliações | 0,440 | 0,158 | 0,131 | 0,431 | 0,450 |
| BM25 com todas as avaliações | 0,461 | 0,175 | 0,147 | 0,409 | 0,517 |
| Neural original | 0,329 | 0,134 | 0,114 | 0,358 | 0,298 |
| Neural original com avaliações | 0,294 | 0,109 | 0,091 | 0,235 | 0,359 |
| **Neural ajustado** | 0,620 | **0,287** | **0,244** | 0,633 | 0,606 |
| Neural ajustado com avaliações | 0,615 | 0,275 | 0,233 | **0,635** | 0,593 |
| Híbrido de 3 listas | 0,628 | 0,282 | 0,239 | **0,635** | 0,619 |
| Híbrido com popularidade | **0,636** | 0,279 | 0,237 | 0,597 | **0,679** |

Fonte: elaborado pelos autores. Em negrito, o método recomendado e o maior valor de cada coluna. "Com avaliações": até 10 por jogo (Quadro 4); "com todas": todas as do treino com 100 caracteres ou mais, sem corte. Híbrido de 3 listas: neural ajustado sem e com avaliações e BM25 com todas. Híbrido com popularidade: neural ajustado e BM25 com todas, ambos com peso para jogos populares no fim do treino.

Duas variações do BM25 com pesos de palavras aprendidos no treino ficaram em 0,415 (sem avaliações) e 0,447 (com avaliações) de Recall@100.

**Tabela 7** — Cobertura, diversidade e novidade dos 10 primeiros resultados no teste

| Método | Cobertura@10 | Diversidade@10 | Novidade@10 (bits) |
|---|---:|---:|---:|
| Popularidade | 0,000 | 0,963 | 7,9 |
| TF-IDF | 0,483 | 0,738 | 18,0 |
| BM25 | 0,510 | 0,780 | 17,7 |
| BM25 com avaliações | 0,609 | 0,818 | 16,8 |
| Neural original | 0,329 | 0,851 | 17,8 |
| **Neural ajustado** | 0,445 | 0,816 | 15,8 |
| Híbrido de 3 listas | 0,443 | 0,799 | 15,5 |
| Híbrido com popularidade | 0,325 | 0,839 | 13,9 |

Fonte: elaborado pelos autores. A cobertura da popularidade é de 10 jogos em 46.533 (0,02%).
