# 4 Busca exata contra ANN: ANN Recall e latência

> **Status:** versão de leitura leve (03/12), aprovada por Matheus e aplicada no Google Docs em 03/12, com o Apêndice B (Figura 7 a inserir). Rascunho longo de Italo: `git show 47242b0:docs/relatorio/04-ann.md`.
> **Origem dos números:** índices em `artefatos/ann/ann_completo.csv` (máquina de Italo; código em `src/ann/benchmark.py`). Tempo total medido em 03/12 na demo, pelo valor "Tempo da busca" da tela (k = 20), com amostra de 105 avaliações da validação (semente 42) e as 5 primeiras medidas descartadas como aquecimento; as curtas usam as 7 primeiras palavras. Duas avaliações longas ficaram sem medida.
> **Figura:** `docs/figuras/relatorio/ann_resumo.png`.

Esta seção responde quanto se perde ao usar a busca aproximada no lugar da exata e quanto se ganha em velocidade. Na **busca exata**, o vetor da consulta é comparado com os vetores dos 46.533 jogos, um a um. Na **busca aproximada** (ANN, *Approximate Nearest Neighbor*), um índice examina só uma parte deles: é mais rápida, mas pode deixar de fora alguns dos vizinhos verdadeiros.

## 4.1 O que se perde e o que se ganha

Foram comparados três índices da biblioteca FAISS (DOUZE *et al.*, 2024), com os vetores do neural ajustado e 2.000 consultas da validação:

a) **HNSW:** liga cada jogo a vizinhos próximos e percorre esse grafo em direção à consulta (MALKOV; YASHUNIN, 2020);

b) **IVF:** separa os jogos em grupos por *k-means* e procura só nos grupos mais próximos; e

c) **IVF-PQ:** usa os mesmos grupos, com os vetores comprimidos para ocupar menos memória.

A Figura 7 usa duas medidas de acerto, que não devem ser confundidas. O **ANN Recall@100** compara o índice com a busca exata: que parte dos 100 jogos ele também devolve. O **Recall@100** compara com a resposta correta: se o jogo procurado está na lista.

**Figura 7** — Busca exata e índices aproximados: tempo mediano por consulta, parte da lista exata mantida e porcentagem das buscas que encontram o jogo correto

![Busca exata e aproximada.](../figuras/relatorio/ann_resumo.png)

Fonte: elaborado pelos autores.

O **HNSW** é a melhor escolha: cerca de 23 vezes mais rápido que a busca exata, encontra o jogo correto praticamente com a mesma frequência. Ele perde 7% da lista exata, mas os jogos perdidos raramente são o procurado. O IVF tem acerto parecido e é mais lento que o HNSW. O IVF-PQ reduz o índice de 191 MB para 5 MB, mas perde metade da lista e passa a errar mais. Os demais ajustes testados estão no Apêndice B.

## 4.2 O usuário espera?

Os tempos da Figura 7 contam só a procura entre os vetores. Antes dela, o modelo precisa transformar o texto da consulta em vetor. A Tabela 2 mostra o tempo somado das duas etapas, medido na demonstração.

**Tabela 2** — Tempo total da busca neural na demonstração, da leitura do texto à lista de jogos, sem o tempo de rede

| Consulta | Tempo mediano | 95% das buscas levam até | Buscas em até 100 ms |
|---|---:|---:|---:|
| Curta, com 7 palavras | 74 ms | 89 ms | 98% |
| Avaliação inteira, com cerca de 33 palavras | 101 ms | 244 ms | 48% |

Fonte: elaborado pelos autores. Foram medidas 100 consultas curtas e 98 avaliações inteiras.

Uma busca curta, como as digitadas numa loja, cabe nos 100 ms adotados como referência na seção 1. Com textos longos, cerca de metade das buscas passa desse limite. O maior custo é transformar o texto em vetor, e não procurar entre os jogos.

## 4.3 Resposta à segunda pergunta

Trocar a busca exata pelo HNSW reduz a procura de 15,9 ms para 0,7 ms, com **perda desprezível de relevância**: o jogo correto deixa de ser encontrado em 4 de cada 1.000 buscas. Com 46.533 jogos, a busca exata ainda seria viável. Como seu custo cresce na proporção do catálogo, a aproximação se torna necessária com milhões de itens.

# Apêndice B – Resultados completos da busca aproximada

**Tabela 8** — Busca exata e aproximada em 2.000 consultas da validação, com o neural ajustado

| Índice e parâmetro | ANN Recall@10 | ANN Recall@100 | Latência mediana (ms) | Latência p95 (ms) | Recall@100 | Tamanho (MB) |
|---|---:|---:|---:|---:|---:|---:|
| Exata (FAISS Flat) | 1,000 | 1,000 | 15,9 | 16,7 | 0,623 | 191 |
| HNSW, efSearch = 16 | 0,784 | 0,527 | 0,16 | 0,25 | 0,573 | 197 |
| HNSW, efSearch = 64 | 0,912 | 0,834 | 0,40 | 0,57 | 0,618 | 197 |
| HNSW, efSearch = 128 | 0,942 | 0,927 | 0,69 | 0,93 | 0,619 | 197 |
| HNSW, efSearch = 512 | 0,966 | 0,988 | 2,22 | 2,95 | 0,623 | 197 |
| IVF, nprobe = 16 | 0,819 | 0,781 | 0,92 | 1,21 | 0,580 | 192 |
| IVF, nprobe = 64 | 0,944 | 0,943 | 3,99 | 4,56 | 0,615 | 192 |
| IVF-PQ, nprobe = 64 | 0,449 | 0,498 | 0,71 | 0,77 | 0,550 | 5 |
| Qdrant, exata | 0,998 | 1,000 | 12,2 | 15,3 | 0,623 | – |
| Qdrant HNSW, hnsw_ef = 128 | 0,983 | 0,991 | 8,0 | 9,6 | 0,623 | – |

Fonte: elaborado pelos autores. Construção: HNSW 3,1 s, IVF 0,7 s, IVF-PQ 3,0 s (16 threads); coleção do Qdrant 22 s. O Qdrant é o índice usado na demonstração, e seus tempos incluem a comunicação com o serviço. Na Figura 7: HNSW com efSearch = 128 e IVF e IVF-PQ com nprobe = 64.
