# 5 Resultados

> **Status:** rascunho de 02/12, a revisar pela dupla.
> **Origem dos números:** `artefatos/teste/resumo_teste.csv` e `metricas_teste.csv` (teste); `artefatos/variacoes/rodadas.csv` (validação). Nota: `docs/notas/T11-teste.md`.

## 5.1 Protocolo

A lista de métodos do teste foi fixada antes de qualquer leitura do teste, com a escolha feita só na validação (14.595 consultas). O teste (12.085 consultas, 52,1% de jogos novos) foi avaliado **uma única vez**, em 02/12/2026, com as métricas oficiais do projeto e bootstrap pareado (1.000 reamostras, IC de 95%). Todos os resultados de qualidade usam busca exata (ver seção 4).

## 5.2 Recuperação e ranqueamento (teste)

**Tabela 14** — Resultados no teste (12.085 consultas)

| Método | Recall@100 | NDCG@10 | Recall@10 | MRR@10 | Cobertura@10 |
|---|---:|---:|---:|---:|---:|
| Popularidade | 0,055 | 0,008 | 0,016 | 0,005 | 0,000 |
| TF-IDF | 0,361 | 0,108 | 0,180 | 0,086 | 0,483 |
| **BM25 (baseline)** | **0,396** | **0,140** | 0,220 | 0,115 | 0,510 |
| BM25 + 10 avaliações | 0,440 | 0,158 | 0,247 | 0,131 | 0,609 |
| BM25 ajustado | 0,415 | 0,148 | 0,236 | 0,121 | 0,557 |
| BM25 ajustado + 10 avaliações | 0,447 | 0,164 | 0,256 | 0,135 | 0,603 |
| BM25 + todas as avaliações | 0,461 | 0,175 | 0,267 | 0,147 | 0,558 |
| **BGE-M3 sem ajuste** | **0,329** | **0,134** | 0,198 | 0,114 | 0,329 |
| BGE-M3 sem ajuste + avaliações | 0,294 | 0,109 | 0,167 | 0,091 | 0,317 |
| **BGE-M3 ajustado** | **0,620** | **0,287** | **0,422** | **0,244** | 0,445 |
| Ajustado + avaliações | 0,615 | 0,275 | 0,409 | 0,233 | 0,416 |
| Híbrido: ajustado + BM25 | 0,628 | 0,282 | 0,420 | 0,239 | 0,443 |
| Híbrido com popularidade | 0,636 | 0,279 | 0,415 | 0,237 | 0,325 |

Fonte: elaborado pelos autores.

**Tabela 15** — Diferenças pareadas no teste (IC de 95%)

| Comparação | Recall@100 | NDCG@10 |
|---|---|---|
| BGE-M3 ajustado − BM25 | +0,224 [+0,215; +0,233] | +0,147 [+0,141; +0,152] |
| BGE-M3 sem ajuste − BM25 | −0,067 [−0,073; −0,060] | −0,006 [−0,011; −0,001] |
| BM25 ajustado − BM25 | +0,019 [+0,015; +0,023] | +0,008 [+0,006; +0,011] |
| BM25 + 10 avaliações − BM25 | +0,044 [+0,039; +0,049] | +0,018 [+0,015; +0,021] |
| Híbrido − BGE-M3 ajustado | +0,008 [+0,005; +0,010] | −0,005 [−0,008; −0,001] |
| Híbrido com popularidade − BGE-M3 ajustado | +0,016 [+0,011; +0,021] | −0,008 [−0,012; −0,003] |

Fonte: elaborado pelos autores.

## 5.3 Jogos novos e conhecidos (teste, Recall@100)

| Método | Jogos novos (6.299) | Jogos conhecidos (5.786) |
|---|---:|---:|
| Popularidade | 0,000 | 0,115 |
| BM25 | 0,445 | 0,343 |
| BM25 + todas as avaliações | 0,409 | 0,517 |
| BGE-M3 sem ajuste | 0,358 | 0,298 |
| **BGE-M3 ajustado** | **0,633** | 0,606 |
| Híbrido com popularidade | 0,597 | **0,679** |

Fonte: elaborado pelos autores.

## 5.4 Leitura

- **Pergunta 1:** o modelo neural ajustado supera o BM25 em 0,224 de Recall@100 e 0,147 de NDCG@10, com intervalos distantes de zero. O mesmo modelo sem ajuste **perde** para o BM25. A busca neural recupera itens mais relevantes que as alternativas simples **desde que ajustada ao domínio**.
- **O ganho vale para jogos novos**, que são metade do teste: 0,633 contra 0,445 do BM25. Os métodos que dependem de avaliações ou de popularidade melhoram os conhecidos e pioram os novos.
- **Os híbridos ampliam pouco o top 100** (+0,008 e +0,016) e **pioram o topo da lista** (NDCG@10 menor, IC abaixo de zero). O método recomendado é o modelo ajustado sozinho.
- **Validação e teste concordam:** modelo ajustado 0,629 → 0,620; BM25 0,381 → 0,396 (ver seção 7).
- **Qualidade da lista:** ver 5.5.

## 5.5 Qualidade da lista (teste, top 10)

**Tabela 16** — Cobertura, diversidade e novidade no top 10 (teste)

| Método | Cobertura@10 | Diversidade@10 | Novidade@10 (bits) |
|---|---:|---:|---:|
| Popularidade | 0,000 | 0,963 | 7,9 |
| TF-IDF | 0,483 | 0,738 | 18,0 |
| BM25 | 0,510 | 0,780 | 17,7 |
| BM25 + 10 avaliações | **0,609** | 0,818 | 16,8 |
| BGE-M3 sem ajuste | 0,329 | 0,851 | 17,8 |
| **BGE-M3 ajustado** | 0,445 | 0,816 | 15,8 |
| Híbrido: ajustado + BM25 | 0,443 | 0,799 | 15,5 |
| Híbrido com popularidade | 0,325 | 0,839 | 13,9 |

Fonte: elaborado pelos autores. Cobertura: fração do catálogo que aparece em algum top 10. Diversidade: dissimilaridade média (TF-IDF) entre os jogos de cada lista. Novidade: −log₂ da popularidade no treino; quanto maior, menos populares os jogos sugeridos.

- O modelo ajustado concentra as sugestões num conjunto menor de jogos que o BM25 (cobertura 0,445 contra 0,510) e sugere jogos um pouco mais populares (novidade 15,8 contra 17,7 bits). O efeito se acentua com popularidade na ordenação (cobertura 0,325; 13,9 bits).
- A diversidade dentro de cada lista fica parecida entre os métodos de texto (0,74 a 0,85). A popularidade tem diversidade alta porque devolve a mesma lista de sucessos variados para qualquer consulta.
- O ganho de relevância do modelo ajustado vem, portanto, com listas um pouco menos variadas no catálogo, uma troca a considerar na seção 7.

## 5.6 Consultas que citam o título (teste, Recall@100)

| Método | Cita o título (329) | Não cita (11.756) |
|---|---:|---:|
| BM25 | 0,924 | 0,381 |
| BGE-M3 sem ajuste | 0,903 | 0,313 |
| **BGE-M3 ajustado** | **0,991** | **0,610** |
| Híbrido: ajustado + BM25 | 0,994 | 0,617 |

Fonte: elaborado pelos autores.

Quando a avaliação cita o título do jogo, todos os métodos de texto acertam quase sempre. A diferença entre eles está nas 97% das consultas que não citam o título, onde o modelo ajustado tem 0,610 contra 0,381 do BM25.
