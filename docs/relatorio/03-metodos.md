# 3 Baselines e modelo neural

> **Status:** rascunho atualizado em 02/12 (modelo neural, ajuste fino, híbrido, reranker e demo), a revisar pela dupla.
> **Convenções:** vírgula decimal; texto impessoal; remissões no formato "(ver seção 7)". Pontos ainda não decididos, não implementados ou sem dados aparecem como **[PENDENTE]**.
> **Origem dos números:** `docs/notas/tuning_*.csv`, `artefatos/metricas.parquet` (validação), `artefatos/catalogo.parquet`, `artefatos/popularidade.parquet` e `artefatos/consultas_val.parquet`.

Esta seção descreve os métodos comparados, a forma como cada um pontua os jogos e como os parâmetros foram escolhidos. Os resultados completos são apresentados na seção 5.

## 3.1 Geração de candidatos e ranqueamento

Todos os métodos recebem a consulta em texto e devolvem até 100 jogos, ordenados por uma pontuação. Os 100 itens correspondem à etapa de geração de candidatos, avaliada pelo Recall@100. A ordem nas 10 primeiras posições é avaliada pelo NDCG@10 (ver seção 1). Nos métodos principais, a mesma pontuação seleciona e ordena os candidatos. Um segundo modelo de ranqueamento (*reranker*) foi testado sobre os 100 candidatos de cada método (seção 3.6) e não entrou na comparação final. Todos usam o mesmo catálogo, de 46.533 jogos, as mesmas consultas e a mesma interface, `buscar(consulta, k)`, usada pela avaliação e pela demonstração. O Quadro 3 resume os métodos.

**Figura 6a** — Arquitetura de busca

![Arquitetura de busca.](../figuras/fluxograma_arquitetura.png)

Fonte: elaborado pelos autores. O fluxo do código está em `../figuras/fluxograma_codigo.png`.

**Quadro 3** — Métodos comparados

| Método | Usa a consulta | Representação do jogo | Pontuação | Situação |
|---|---|---|---|---|
| Popularidade | não | quantidade de avaliações no treino | a própria quantidade | implementado |
| TF-IDF | sim | vetor esparso de termos | similaridade do cosseno | implementado |
| BM25 (variante) | sim | índice esparso de termos | soma por termo | implementado |
| BGE-M3 sem ajuste | sim | *embedding* denso (1.024 dimensões) | cosseno | implementado |
| BGE-M3 ajustado (principal) | sim | *embedding* denso, modelo ajustado com avaliações do treino | cosseno | implementado |
| Híbrido (BM25 + neural) | sim | as duas anteriores | *Reciprocal Rank Fusion* | implementado |
| *Reranker* (variação) | sim | consulta e jogo lidos juntos (*cross-encoder*) | nota do modelo | testado, fora do teste |

Fonte: elaborado pelos autores.

O texto pesquisado de cada jogo é a concatenação de título, *features* e descrição, sem as marcações HTML (ver seção 2). Nas variações "com avaliações", até 10 avaliações do treino, as mais votadas, com até 500 caracteres cada, são acrescentadas ao texto do jogo; jogos novos não têm avaliações no treino e ficam com o texto original.

## 3.2 Popularidade

O método ordena os jogos pela quantidade de avaliações recebidas no treino, contando todas as notas, e devolve a mesma lista para qualquer consulta. Empates são resolvidos pela ordem do `parent_asin`. Serve como piso de comparação: um método que lê a consulta precisa superar uma lista que a ignora.

Dos 46.533 jogos, 43.009 têm ao menos uma avaliação no treino. Os outros 3.524 ficam empatados em zero, no fim da ordenação, e na prática não são recomendados. Por isso, o método não acerta consultas cujo jogo é novo (ver seções 2 e 5). Entre os cinco primeiros há um item com título de livro, *American Sniper*, classificado como jogo pela fonte (ver seção 7).

## 3.3 Métodos léxicos

Os dois métodos convertem o texto para minúsculas, consideram palavras com dois caracteres ou mais e removem 318 *stopwords* da lista em inglês do scikit-learn (PEDREGOSA *et al.*, 2011). Não há redução ao radical (*stemming*): *game* e *games* são termos diferentes. Um jogo sem nenhum termo em comum com a consulta não é retornado, de modo que a lista pode ter menos de 100 itens, o que ocorreu em 6 das 14.595 consultas de validação, em cada método léxico.

### 3.3.1 TF-IDF

Cada jogo e cada consulta são representados por um vetor com uma dimensão por termo. São usados unigramas e bigramas. O peso de um termo é o produto da sua frequência no texto (TF) pelo inverso da frequência nos documentos (IDF), de modo que termos raros no catálogo pesam mais:

`IDF(t) = ln((1 + N) / (1 + n_t)) + 1`

em que *N* é o número de jogos e *n_t*, o número de jogos que contêm o termo. No texto do jogo, a frequência é a contagem simples; na consulta, é `1 + ln(contagem)`, o que reduz o peso da repetição em avaliações longas. Os vetores são normalizados (norma L2), e a pontuação é a similaridade do cosseno. Entram no vocabulário os termos presentes em ao menos 1 jogo e em no máximo 30% dos jogos (`min_df` = 1, `max_df` = 0,3).

### 3.3.2 BM25

O BM25 (ROBERTSON; ZARAGOZA, 2009) também soma pesos de termos em comum, com duas diferenças principais: o ganho com a repetição de um termo no jogo é limitado pelo parâmetro *k1*, e textos mais longos que a média são penalizados na intensidade definida por *b*. Utilizou-se a biblioteca `bm25s`, versão 0.3.16, na variante `lucene`, apenas com unigramas.

Nas avaliações usadas como consulta, o texto é longo (mediana de 41 palavras na validação) e contém muitas palavras pouco informativas. Por isso, cada termo da consulta é multiplicado pela sua contagem e também pelo IDF:

`score(q, d) = Σ_t  c(t, q) × IDF(t) × IDF(t) × f(t, d) / [f(t, d) + k1 × (1 − b + b × |d| / média)]`

`IDF(t) = ln(1 + (N − n_t + 0,5) / (n_t + 0,5))`

em que *c(t, q)* é a contagem do termo na consulta, *f(t, d)*, a contagem no jogo, *|d|*, o número de termos do texto do jogo e *média*, o tamanho médio no catálogo. O segundo fator IDF não faz parte do BM25 padrão. O método deste trabalho é, portanto, uma **variante** do BM25, e os resultados devem ser lidos como tal.

### 3.3.3 Ajuste de parâmetros

Os parâmetros foram escolhidos somente na validação, dividida no tempo em duas metades: a mais antiga (A) escolhe a configuração e a mais recente (B) verifica se o ganho se mantém em consultas que não participaram da escolha. A busca em grade foi feita em etapas. Entre as configurações com Recall@100 a até 0,005 do melhor, escolheu-se a de maior NDCG@10; diferenças de NDCG@10 inferiores a 0,0005 foram desempatadas pelo Recall@100. O teste não foi usado. A Tabela 10 mostra o efeito de cada etapa.

**Tabela 10** — Efeito de cada etapa do ajuste (validação)

| Configuração | Recall@100 (A) | NDCG@10 (A) | Recall@100 (B) | NDCG@10 (B) |
|---|---:|---:|---:|---:|
| BM25 inicial: 33 *stopwords*, *k1* = 1,5, *b* = 0,75 | 0,2618 | 0,0897 | 0,2645 | 0,0964 |
| BM25 com 318 *stopwords* | 0,3274 | 0,1172 | 0,3313 | 0,1191 |
| BM25 com *k1* = 4 | 0,3512 | 0,1241 | 0,3539 | 0,1196 |
| BM25 com IDF no termo da consulta | 0,3759 | 0,1302 | 0,3790 | 0,1273 |
| **BM25 adotado** (*b* = 0,6) | **0,3774** | **0,1326** | **0,3842** | **0,1305** |
| TF-IDF inicial: `min_df` = 2, `max_df` = 1 | 0,3412 | 0,0934 | 0,3475 | 0,0873 |
| TF-IDF com `min_df` = 1, `max_df` = 0,5 | 0,3544 | 0,1006 | 0,3572 | 0,0907 |
| TF-IDF com repetição logarítmica na consulta | 0,3582 | 0,1043 | 0,3620 | 0,0941 |
| **TF-IDF adotado** (`max_df` = 0,3) | **0,3584** | **0,1039** | **0,3616** | **0,0942** |

Fonte: elaborado pelos autores. Cada linha acumula as mudanças anteriores do mesmo método.

No BM25, a maior parte do ganho de Recall@100 veio da lista maior de *stopwords* (6,6 pontos percentuais em A), seguida do IDF na consulta (2,5 pontos) e de *k1* (2,4 pontos). Esses ganhos dependem da ordem das etapas e não medem o efeito isolado de cada mudança. Na configuração inicial, o TF-IDF superava o BM25 em Recall@100; após o ajuste dos dois, a ordem se inverte. Na metade B, a diferença BM25 − TF-IDF é de 0,0226 em Recall@100 (IC 95%: 0,0169 a 0,0285) e de 0,0363 em NDCG@10 (IC 95%: 0,0324 a 0,0402). A comparação é entre as duas **configurações** completas, que diferem também no uso de bigramas, e não apenas entre as duas fórmulas.

A lista de *stopwords* remove palavras presentes em nomes de jogos, como *call* e *fire*: a busca por *Call of Duty* considera apenas *duty*. A busca em etapas não testa todas as combinações, e a validação foi reutilizada em várias rodadas (ver seção 7).

A Tabela 11 resume o desempenho dos baselines na validação completa.

**Tabela 11** — Baselines com os parâmetros adotados (validação completa, 14.595 consultas)

| Método | Recall@100 | NDCG@10 |
|---|---:|---:|
| Popularidade | 0,0597 | 0,0053 |
| TF-IDF | 0,3600 | 0,0991 |
| BM25 | **0,3808** | **0,1315** |

Fonte: elaborado pelos autores. Os intervalos de confiança, as demais métricas e os segmentos estão na seção 5.

O BM25 é adotado como o principal baseline léxico. Ainda assim, em 59,7% das consultas de validação nem o BM25 nem o TF-IDF colocam o jogo relevante entre os 100 primeiros. Esse é o espaço em que o modelo neural e a busca híbrida podem acrescentar.

## 3.4 Modelo neural

Um modelo de *embedding* converte um texto em um vetor denso, no qual textos de significado próximo tendem a ficar próximos. Diferentemente dos métodos léxicos, a correspondência não exige palavras em comum. O mesmo modelo vetoriza as consultas e os jogos; os vetores do catálogo são calculados uma vez, e cada consulta é vetorizada no momento da busca. Os candidatos são os jogos de vetores mais próximos do vetor da consulta.

### 3.4.1 BGE-M3 sem ajuste

Utilizou-se o BGE-M3 (CHEN *et al.*, 2024), modelo multilíngue de 568 milhões de parâmetros, apenas com o vetor denso. O Quadro 4 registra a configuração.

**Quadro 4** — Configuração do modelo neural

| Item | Valor |
|---|---|
| Modelo | `BAAI/bge-m3`, revisão `5617a9f6`, vetor denso (token CLS) |
| Dimensão do vetor | 1.024 |
| Limite de *tokens* | 2.048; cortam 0,86% dos jogos e 0,08% das consultas |
| Normalização e similaridade | vetores de norma 1; produto interno = cosseno |
| Índice usado nos resultados de qualidade | busca exata sobre todos os 46.533 jogos (a busca aproximada é tratada na seção 4) |
| Equipamento | NVIDIA RTX 3080 (10 GB), 62 GB de RAM; inferência em fp16, vetores gravados em float32 |
| Tempo de vetorização (modelo ajustado) | catálogo 277 s; 14.595 consultas de validação 27 s |

Fonte: elaborado pelos autores.

Sem ajuste, o modelo perde para o BM25 na validação (Recall@100 de 0,300 contra 0,381). Avaliação e descrição de produto são textos de tipos diferentes: "meu filho jogou o verão inteiro com os amigos" não se parece, para um modelo genérico, com "simulador de fazenda com modo cooperativo".

### 3.4.2 Ajuste fino com avaliações do treino

O modelo foi ajustado com pares (avaliação do treino → jogo avaliado), por aprendizado contrastivo: a perda aproxima o vetor da avaliação do vetor do seu jogo e o afasta dos demais jogos do lote (255 negativos por avaliação, lote de 256 sem jogo repetido) e de 3 negativos difíceis por par, isto é, jogos parecidos mas errados, minerados por um modelo já ajustado. Usaram-se apenas avaliações com nota 4 ou 5 e ao menos 100 caracteres, todas anteriores ao fim do treino. O ajuste não altera o texto dos jogos, de modo que a comparação com os métodos léxicos usa a mesma informação de catálogo.

O ajuste foi feito em rodadas, cada uma alterando um fator em relação à melhor anterior; a vencedora em Recall@100 na validação (empate abaixo de 0,01, decidido pelo NDCG@10) seguia adiante (Tabela 12).

**Tabela 12** — Rodadas do ajuste fino (validação)

| Rodada | O que mudou | Recall@100 | NDCG@10 |
|---|---|---:|---:|
| Sem ajuste | — | 0,300 | 0,110 |
| A | 144 mil pares (até 10 por jogo), 1 época | 0,518 | 0,193 |
| T1 | escala da perda 20 → 50 | 0,521 | 0,195 |
| T2 | + 3 negativos difíceis por par | 0,535 | 0,218 |
| T4 | taxa de aprendizado 1e-5 → 2e-5 | 0,554 | 0,233 |
| T6 | 2 épocas | 0,577 | 0,242 |
| F | até 50 avaliações por jogo (302 mil pares) | 0,621 | 0,282 |
| **F2 (adotada)** | negativos minerados pela F, +1 época | **0,629** | **0,289** |

Fonte: elaborado pelos autores. Testadas e descartadas: só pares sem ruído (0,517) e lote de 1.024 (0,532).

O treino usou precisão mista (fp16 com pesos mestres em fp32), estado do otimizador na memória principal e GradCache, que permite o lote de 256 com memória de vídeo limitada. A rodada F2 é o **modelo neural principal** deste trabalho. Uma variação treinada com avaliações também no texto do jogo (F2_rev) empatou com ela e não foi adotada.

## 3.5 Busca híbrida

A combinação do BM25 com o modelo neural usa *Reciprocal Rank Fusion* (RRF) (CORMACK; CLARKE; BÜTTCHER, 2009):

`RRF(d) = Σ_m  w_m / (c + posição_m(d))`

A fusão usa apenas a posição do jogo em cada lista, o que dispensa converter pontuações de escalas diferentes. O modelo neural tem peso 1, e o BM25, peso *w*; *c* e *w* foram escolhidos na metade mais antiga da validação. Foram testadas todas as combinações entre quatro versões do BM25 (oficial, com avaliações, ajustado e ajustado com avaliações) e seis versões do modelo neural (seção 6). Com o modelo sem ajuste, a fusão eleva o Recall@100 de 0,300 para até 0,458; com o modelo ajustado, o ganho máximo é de 0,004. Na demonstração, o híbrido junta o modelo ajustado e o BM25 com *c* = 60 e *w* = 0,1.

## 3.6 Reordenação (*reranker*)

Testou-se a arquitetura em duas etapas: os 100 candidatos de cada método são reordenados por um *cross-encoder*, o `bge-reranker-v2-m3`, que lê a consulta e o texto do jogo juntos e devolve uma nota. Por ser mais caro, ele só é aplicado aos candidatos e não altera o Recall@100. A avaliação usou uma amostra fixa de 2.000 consultas da validação e todas as 24 primeiras etapas, pontuando cada par (consulta, jogo) uma única vez.

Sem ajuste, o *reranker* reduz o NDCG@10 do modelo ajustado de 0,304 para 0,163. Ele foi treinado com perguntas de busca, não com avaliações. Ajustado com os mesmos pares do bi-encoder, chegou a 0,272 no primeiro terço da época e piorou no segundo (0,267), com a perda de treino ainda em queda; o treino foi interrompido por regra definida antes. O *reranker* ajustado melhora os métodos mais fracos (BM25: 0,138 → 0,228), mas não supera o modelo ajustado sozinho e, por regra fixada antes, não entrou no teste. A combinação das duas ordens é discutida na seção 7, como proposta de teste A/B.

## 3.7 Sistema de demonstração

O Amazontins é uma plataforma própria, criada para mostrar o experimento em funcionamento. Foi desenvolvida em FastAPI, com páginas em Jinja2 e HTMX, e lê o mesmo catálogo em Parquet usado na avaliação. A busca chama os mesmos motores, pela interface `buscar(consulta, k)`. A interface identifica a demonstração como acadêmica e não usa a marca da Amazon.

A página inicial (Figura 7) recebe a consulta e lista os jogos mais avaliados no treino, isto é, o baseline de popularidade. Itens suspeitos de não serem jogos recebem o selo "categoria suspeita" (ver seção 7).

**Figura 7** — Página inicial com busca e jogos mais avaliados

![Página inicial do Amazontins.](../figuras/web/01_loja_populares.png)

Fonte: elaborado pelos autores.

Na busca (Figura 8), o método é escolhido por botões: BM25, TF-IDF ou popularidade. A tela mostra o tempo da busca e, nos métodos léxicos, as palavras que mais pesaram em cada resultado. Esse tempo é apenas informativo; a medição de latência é tratada na seção 4.

**Figura 8** — Resultados do BM25 para a consulta *farming game with co-op multiplayer*

![Resultados da busca pelo BM25.](../figuras/web/02_busca_resultados.png)

Fonte: elaborado pelos autores.

A página do jogo (Figura 9) explica a pontuação léxica, com a contribuição de cada termo e os trechos do texto em que ele aparece. No exemplo, o terceiro resultado deve 96% da pontuação à palavra *farming*, cerca de 4% a *multiplayer* e uma parcela próxima de zero a *game*.

**Figura 9** — Contribuição de cada termo para a pontuação de um resultado

![Página de detalhes com a contribuição de cada termo.](../figuras/web/03_detalhes_jogo.png)

Fonte: elaborado pelos autores.

A busca oferece também o modelo neural ajustado e o híbrido, cada um sem e com avaliações no texto do jogo, com selos que indicam quanto cada jogo subiu ou caiu ao ligar as avaliações. A consulta é vetorizada pelo modelo ajustado, e os vizinhos mais próximos são buscados no Qdrant, com índice HNSW (ver seção 4). Os três jogos sem título do catálogo ficam ocultos apenas na demonstração (ver seção 7). A página "Experimentos" resume o ajuste fino, as variações, os híbridos e o *reranker* na validação.

**Figura 10a** — Busca neural (modelo ajustado) para *relaxing farming game to play with friends*

![Busca neural.](../figuras/web/06_busca_neural.png)

Fonte: elaborado pelos autores.

**Figura 10b** — A mesma busca em português: modelo neural (esquerda) e BM25 (direita)

![Busca em português pelo modelo neural.](../figuras/web/07_busca_pt_neural.png) ![Busca em português pelo BM25.](../figuras/web/08_busca_pt_bm25.png)

Fonte: elaborado pelos autores. O BGE-M3 é multilíngue e mantém essa capacidade depois do ajuste: a consulta em português encontra jogos de fazenda descritos em inglês, enquanto o BM25 casa apenas palavras como *para*, *jogo* e *com*. Demonstração qualitativa, não avaliada.

**Figura 10c** — Busca neural com avaliações no texto do jogo, com o movimento de cada resultado

![Busca neural com avaliações.](../figuras/web/09_neural_com_reviews.png)

Fonte: elaborado pelos autores. A página "Experimentos" (`../figuras/web/10_experimentos.png`) reúne o teste, o ajuste fino, as variações, os híbridos, a busca aproximada e o *reranker*.

**[PENDENTE]** Comparação lado a lado (`/comparar`, do Matheus) e execução em Docker.

## Referências desta seção

CHEN, Jianlv *et al.* **M3-Embedding**: multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. arXiv, 2024. DOI: 10.48550/arXiv.2402.03216. Disponível em: https://arxiv.org/abs/2402.03216. Acesso em: 26 nov. 2026.

CORMACK, Gordon V.; CLARKE, Charles L. A.; BÜTTCHER, Stefan. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *In*: INTERNATIONAL ACM SIGIR CONFERENCE ON RESEARCH AND DEVELOPMENT IN INFORMATION RETRIEVAL, 32., 2009, Boston. **Proceedings** [...]. New York: ACM, 2009. p. 758-759. DOI: 10.1145/1571941.1572114. Disponível em: https://doi.org/10.1145/1571941.1572114. Acesso em: 26 nov. 2026.

HOU, Yupeng *et al.* **Bridging language and items for retrieval and recommendation**: benchmarking LLMs as semantic encoders. arXiv, 2024. DOI: 10.48550/arXiv.2403.03952. Disponível em: https://arxiv.org/abs/2403.03952. Acesso em: 19 nov. 2026.

PEDREGOSA, Fabian *et al.* Scikit-learn: machine learning in Python. **Journal of Machine Learning Research**, v. 12, p. 2825-2830, 2011. Disponível em: https://jmlr.org/papers/v12/pedregosa11a.html. Acesso em: 26 nov. 2026.

ROBERTSON, Stephen; ZARAGOZA, Hugo. The probabilistic relevance framework: BM25 and beyond. **Foundations and Trends in Information Retrieval**, v. 3, n. 4, p. 333-389, 2009. DOI: 10.1561/1500000019. Disponível em: https://doi.org/10.1561/1500000019. Acesso em: 26 nov. 2026.
