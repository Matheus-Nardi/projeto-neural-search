# 4 Busca exata contra busca aproximada (ANN)

> **Status:** rascunho de 02/12, a revisar pela dupla.
> **Origem dos números:** `artefatos/ann/ann_completo.csv`, `artefatos/ann/info.json`; código em `src/ann/benchmark.py`.

## 4.1 O que se compara

Depois que os jogos viram vetores, cada busca precisa encontrar os vetores mais próximos do vetor da consulta. A **busca exata** compara a consulta com os 46.533 jogos, um a um, e garante o resultado correto, mas o custo cresce na proporção do catálogo. A **busca aproximada** (ANN, *Approximate Nearest Neighbor*) usa um índice para examinar só uma parte dos vetores: reduz a latência e aceita a possibilidade de não devolver alguns dos vizinhos verdadeiros.

A ANN não altera o modelo nem o que ele considera parecido; altera apenas a forma de procurar. Por isso, os resultados de qualidade das seções 3 e 5 usam a busca exata, e esta seção mede, à parte, quanto se perde e quanto se ganha com a aproximação. Usaram-se os vetores do modelo neural adotado (BGE-M3 ajustado, seção 3.4.2).

## 4.2 Índices e medidas

Foram avaliadas as estruturas apresentadas na disciplina, com a biblioteca FAISS 1.16:

- **HNSW**: grafo em camadas; cada jogo liga-se a 16 vizinhos (padrão do Qdrant), e a busca percorre o grafo em direção à consulta. O parâmetro `efSearch` define quantos caminhos ficam abertos.
- **IVF**: os vetores são agrupados por *k-means* em 256 grupos, e a busca examina só os `nprobe` grupos mais próximos da consulta.
- **IVF-PQ**: o IVF com cada vetor comprimido em 64 *bytes* por *Product Quantization*, contra 4.096 *bytes* do vetor original.
- **Qdrant HNSW**: o índice usado na demonstração, com a mesma configuração (`m` = 16, `ef_construct` = 100), consultado pela API HTTP.

As medidas seguem a disciplina:

- **ANN Recall@K**: fração dos K jogos devolvidos pela busca exata que o índice também devolve. Mede a perda causada pela aproximação, não a relevância.
- **Recall@100 de relevância**: se o jogo certo da avaliação continua entre os 100 primeiros. Mostra quanto da perda chega ao usuário.
- **Latência por consulta** (mediana e percentil 95), em uma *thread*, só a busca no índice (o vetor da consulta já calculado).
- **Tempo de construção e tamanho** do índice.

Usou-se uma amostra fixa de 2.000 consultas da validação (semente 42), num Intel Xeon E5-2697A v4.

## 4.3 Resultados

**Tabela 13** — Busca exata contra aproximada (2.000 consultas da validação, modelo ajustado)

| Índice | Parâmetro | ANN Recall@10 | ANN Recall@100 | Latência mediana | Latência p95 | Recall@100 de relevância | Tamanho |
|---|---|---:|---:|---:|---:|---:|---:|
| **Exata (FAISS Flat)** | — | 1,000 | 1,000 | **15,9 ms** | 16,7 ms | **0,623** | 191 MB |
| HNSW | `efSearch` = 16 | 0,784 | 0,527 | 0,16 ms | 0,25 ms | 0,573 | 197 MB |
| HNSW | `efSearch` = 64 | 0,912 | 0,834 | 0,40 ms | 0,57 ms | 0,618 | 197 MB |
| **HNSW** | **`efSearch` = 128** | **0,942** | **0,927** | **0,69 ms** | 0,93 ms | **0,619** | 197 MB |
| HNSW | `efSearch` = 512 | 0,966 | 0,988 | 2,22 ms | 2,95 ms | 0,623 | 197 MB |
| IVF | `nprobe` = 16 | 0,819 | 0,781 | 0,92 ms | 1,21 ms | 0,580 | 192 MB |
| IVF | `nprobe` = 64 | 0,944 | 0,943 | 3,99 ms | 4,56 ms | 0,615 | 192 MB |
| IVF-PQ | `nprobe` = 64 | 0,449 | 0,498 | 0,71 ms | 0,77 ms | 0,550 | **5 MB** |
| Qdrant, exata | — | 0,998 | 1,000 | 12,2 ms | 15,3 ms | 0,623 | — |
| Qdrant HNSW | `hnsw_ef` = 128 | 0,983 | 0,991 | 8,0 ms | 9,6 ms | 0,623 | — |

Fonte: elaborado pelos autores. Construção: HNSW 3,1 s, IVF 0,7 s, IVF-PQ 3,0 s (16 *threads*); coleção do Qdrant 22 s.

**Figura 10** — ANN Recall@10 contra latência (escala logarítmica)

![Recall contra latência.](../figuras/ann_recall_latencia.png)

Fonte: elaborado pelos autores.

## 4.4 Leitura

- **No tamanho deste catálogo, a busca exata já é rápida:** 16 ms por consulta numa *thread*, abaixo do que o usuário percebe.
- **O HNSW é o melhor compromisso:** com `efSearch` = 128, fica 23 vezes mais rápido e devolve 93% do top 100 exato; o Recall@100 de relevância cai só de 0,623 para 0,619. Os vizinhos que ele perde raramente são o jogo certo.
- **O IVF é dominado pelo HNSW:** para chegar a recall parecido, precisa de 4 ms.
- **O PQ troca precisão por memória:** o índice fica 35 vezes menor, mas recupera só metade do top 100, e a relevância cai 0,073. Com 64 *bytes* para 1.024 dimensões, a compressão é forte demais para este uso.
- **No Qdrant, a comunicação domina:** cerca de 6 ms por consulta vão para a ida e volta HTTP, por isso a busca exata (12 ms) e o HNSW (8 ms) ficam próximos. Na demonstração, isso some diante da vetorização da consulta na CPU.

**Resposta à pergunta 2:** substituir a busca exata pelo HNSW custa uma perda desprezível de relevância (0,004 de Recall@100) e reduz a latência de 16 ms para 0,7 ms. Neste catálogo, a aproximação é opcional. Ela se torna necessária quando o catálogo cresce: o custo da busca exata cresce na proporção do número de itens (cerca de 35 segundos por consulta, por extrapolação linear, para 100 milhões de itens), enquanto o do HNSW cresce bem mais devagar.

**Limitações:** latências medidas numa máquina com outros processos em execução; uma única configuração de construção por índice (`M` = 16, 256 grupos, 64 *bytes* no PQ); a extrapolação para catálogos maiores não foi medida.
