# 3 Baselines e modelo neural

> **Status:** aprovada por Matheus e aplicada no Google Docs em 03/12. Números do ajuste fino e dos híbridos: `docs/notas/I02.md`, `I03.md` e `I03-rodadas.md`.
> **Convenções:** vírgula decimal; texto impessoal; **[PENDENTE]** marca o que falta; [FIGURA] descreve o que cada figura, inserida à mão, precisa mostrar.

## 3.1 Geração de candidatos e ranqueamento

A busca é analisada em duas etapas: a geração de candidatos reduz os 46.533 jogos a 100, avaliada pelo Recall@100, e o ranqueamento define a ordem, avaliada pelo NDCG@10 nas 10 primeiras posições. Nos métodos comparados no teste, a mesma pontuação faz as duas etapas. Também foi avaliado um segundo modelo só para reordenar os 100 candidatos, o *reranker* (ver seção 3.5). A Figura 3 mostra o caminho de uma consulta até a lista exibida.

**Figura 3** — Arquitetura da busca: da consulta em texto à lista ordenada, com a geração de candidatos e o ranqueamento de cada método

[FIGURA: consulta → método (popularidade, TF-IDF, BM25, neural) sobre o catálogo de 46.533 jogos → 100 candidatos → ordenação → 10 primeiros. Híbrido como combinação de BM25 e neural, marcado como pendente.]

Fonte: elaborado pelos autores.

O Quadro 3 descreve as duas etapas por quatro aspectos: o que cada uma recebe, o que prioriza, que sinais usa e quanto custa avaliar cada item. A primeira precisa ser barata, porque procura no catálogo inteiro; a segunda pode custar mais, porque recebe poucos candidatos.

**Quadro 3** — Etapas da busca segundo os quatro aspectos da arquitetura: entrada, prioridade, sinais e custo por item

| Aspecto | Geração de candidatos | Ranqueamento |
|---|---|---|
| Entrada | consulta e catálogo inteiro (46.533 jogos) | consulta e 100 candidatos |
| Prioridade | velocidade e cobertura: não perder o jogo correto | ordem final: jogo correto no alto da lista |
| Sinais | similaridade entre *embeddings* ou palavras em comum | a mesma pontuação; nos híbridos, a posição em cada lista; no *reranker*, a leitura conjunta da consulta e do jogo |
| Custo por item | baixo: os vetores dos jogos já estão prontos, e o índice HNSW procura em 0,7 ms por consulta (ver seção 4) | quase nulo ao reaproveitar a pontuação; alto com o *reranker*, que processa cada par de consulta e jogo |

Fonte: elaborado pelos autores.

O conjunto de dados não registra cliques nem sessões de navegação; por isso, sinais como probabilidade de clique e de conversão não entram no ranqueamento.

Todos os métodos usam o mesmo catálogo e as mesmas consultas, de modo que as diferenças nos resultados vêm do método e do texto pesquisado. A Figura 4 resume como o experimento foi implementado, da preparação dos dados à avaliação e à demonstração.

**Figura 4** — Fluxo do experimento, dos arquivos originais do conjunto de dados às métricas e à demonstração

[FIGURA: arquivos originais (avaliações e metadados) → preparação (catálogo, consultas e popularidade) → busca por método (100 jogos por consulta) → avaliação (métricas). A demonstração usa os mesmos métodos.]

Fonte: elaborado pelos autores.

## 3.2 Baselines

O Quadro 4 apresenta os métodos comparados.

**Quadro 4** — Métodos comparados, com a representação de cada jogo e a forma de pontuação

| Método | Representação do jogo | Pontuação |
|---|---|---|
| Popularidade | quantidade de avaliações no treino | a própria quantidade; ignora a consulta |
| TF-IDF | vetor esparso de palavras e pares de palavras | similaridade do cosseno |
| BM25 (variante) | índice esparso de palavras | soma dos pesos dos termos em comum |
| Neural original | vetor denso (*embedding*) do BGE-M3 como publicado | similaridade do cosseno |
| Neural ajustado | vetor denso do BGE-M3 treinado com avaliações de jogos | similaridade do cosseno |
| Híbrido | listas do BM25 e do neural ajustado | fusão das posições |

Fonte: elaborado pelos autores.

A **popularidade** devolve a mesma lista para qualquer consulta e é o piso de comparação. Dos jogos do catálogo, 3.524 não têm avaliação no treino e, na prática, não são recomendados.

O **TF-IDF** representa cada texto por um vetor em que termos raros no catálogo pesam mais, e compara consulta e jogo pelo cosseno. O **BM25** (ROBERTSON; ZARAGOZA, 2009) também soma pesos de termos em comum, mas limita o ganho com a repetição de uma palavra no texto do jogo e compensa o tamanho desse texto. As consultas deste estudo são longas, com mediana de 41 palavras na validação, muitas delas pouco informativas. Por isso, o peso dos termos raros foi reforçado também no lado da consulta, o que o BM25 padrão não faz. O método usado é, portanto, uma **variante** do BM25. Os dois métodos removem as palavras muito comuns do inglês (*stopwords*, lista do scikit-learn; PEDREGOSA *et al.*, 2011), não reduzem palavras ao radical e só retornam jogos com algum termo em comum com a consulta.

## 3.3 Texto do jogo: sem e com avaliações

Cada método que lê a consulta é testado com duas versões do texto do jogo, mostradas no Quadro 5. A comparação responde se o que outras pessoas escreveram sobre um jogo ajuda a encontrá-lo.

**Quadro 5** — Versões do texto pesquisado de cada jogo, usadas em todos os métodos que leem a consulta

| Versão | Conteúdo | Jogos com texto ampliado |
|---|---|---|
| Sem avaliações | título, *features* e descrição | nenhum (versão base) |
| Com avaliações | o texto base e até 10 avaliações do treino, as mais votadas, com até 500 caracteres cada | 78,7% do catálogo |

Fonte: elaborado pelos autores.

Somente avaliações do período de treino entram no texto, para que nenhuma consulta de validação ou de teste faça parte do que é pesquisado. Os jogos sem avaliação elegível mantêm o texto base. O BM25 também foi testado com todas as avaliações do treino com 100 caracteres ou mais, sem corte. As versões são comparadas na seção 5 e no Apêndice A; o TF-IDF com avaliações foi medido somente na validação, em que passou de 36 para 43 acertos em cada 100 buscas.

## 3.4 Ajuste dos parâmetros

Os parâmetros do TF-IDF e do BM25 foram escolhidos somente na validação, dividida no tempo em duas metades: a mais antiga escolhe a configuração, e a mais recente confere se o ganho se mantém. O teste não foi usado. Na metade mais recente, com o texto base, o ajuste elevou o Recall@100 do BM25 de 0,265 para 0,384 e o do TF-IDF de 0,348 para 0,362. No BM25, a maior parte do ganho veio de uma lista maior de *stopwords*, que também remove palavras presentes em nomes de jogos: a busca por *Call of Duty* considera apenas *duty*. Os mesmos parâmetros são usados na versão com até 10 avaliações; na versão com todas, os do BM25 foram escolhidos de novo, também na validação.

## 3.5 Modelo neural e busca híbrida

Um modelo de *embedding* converte textos em vetores, de modo que textos de significado próximo tendem a ficar próximos, mesmo sem palavras em comum. Consultas e jogos são vetorizados pelo mesmo modelo, o BGE-M3 (CHEN *et al.*, 2024), e os candidatos são os jogos de vetores mais similares ao da consulta (ver seção 4). O modelo é usado de duas formas.

O **neural original** é o BGE-M3 como foi publicado, sem treino adicional. Ele reconhece textos de sentido parecido, mas não foi preparado para ligar a opinião de um jogador à descrição de uma loja.

O **neural ajustado** é o mesmo modelo depois de um ajuste fino. Ele recebeu cerca de 302 mil pares formados por uma avaliação do treino e o jogo avaliado, com nota 4 ou 5. A cada par, o treino aproxima o vetor da avaliação do vetor do jogo certo e o afasta dos vetores de outros jogos, entre eles alguns parecidos, mas errados (aprendizado contrastivo). Nenhuma avaliação da validação ou do teste foi usada no treino, e o texto dos jogos não muda. As versões do ajuste foram comparadas na validação, e a melhor foi levada ao teste. O Quadro 6 reúne a configuração.

**Quadro 6** — Configuração do modelo neural usado na comparação

| Item | Valor |
|---|---|
| Modelo | BGE-M3 (`BAAI/bge-m3`), somente vetor denso |
| Ajuste fino | 301.799 pares do treino, até 50 por jogo |
| Dimensão do vetor | 1.024 |
| Limite de *tokens* | 2.048; corta 0,86% dos jogos e 0,08% das consultas |
| Similaridade | cosseno, com vetores de norma 1 |
| Equipamento | placa de vídeo NVIDIA RTX 3080, de 10 GB |
| Tempo de vetorização | 277 s para o catálogo inteiro |

Fonte: elaborado pelos autores.

A **busca híbrida** junta as listas de mais de um método por *Reciprocal Rank Fusion* (CORMACK; CLARKE; BÜTTCHER, 2009): cada jogo soma *peso* / (*c* + posição) em cada lista, e os mais bem colocados no conjunto ficam no topo. O peso e o *c* foram escolhidos na validação. O Quadro 7 separa as combinações usadas.

**Quadro 7** — Combinações usadas na busca híbrida e onde cada uma aparece

| Híbrido | Listas combinadas | Uso |
|---|---|---|
| Simples | neural ajustado e BM25 | demonstração |
| De 3 listas | neural ajustado sem avaliações, neural ajustado com avaliações e BM25 com todas as avaliações | teste |
| Com popularidade | neural ajustado e BM25 com todas as avaliações, ambos com peso para jogos populares no fim do treino | teste |

Fonte: elaborado pelos autores.

Por fim, testou-se um ***reranker***, modelo que lê a consulta e o texto de cada candidato juntos para reordenar os 100 jogos. Em uma amostra de 2.000 consultas da validação, ele melhorou os métodos mais fracos, mas sozinho piorou a ordem do neural ajustado. Por isso, pela regra definida antes do teste, ficou fora da comparação final.

## 3.6 Demonstração

Uma loja acadêmica própria, o Amazontins, executa os mesmos métodos da avaliação. Na tela de busca, é possível escolher o método e a versão do texto, ver o tempo de resposta e, nos métodos de palavras, identificar as que mais pesaram em cada jogo (Figura 5). As buscas neural e híbrida usam o neural ajustado e o índice HNSW do Qdrant.

**Figura 5** — Busca na demonstração Amazontins: escolha do método e da versão do texto, tempo de resposta e resultados do BM25 para a consulta *farming game with co-op multiplayer*

![Resultados da busca pelo BM25.](../figuras/web/02_busca_resultados.png)

Fonte: elaborado pelos autores.

Ao abrir um resultado, a página do jogo explica a pontuação. A Figura 6 mostra o terceiro jogo da mesma busca: a palavra *farming* responde por 96% da pontuação, e *multiplayer*, por cerca de 4%.

**Figura 6** — Página de detalhes do terceiro resultado da busca: contribuição de cada palavra para a pontuação do BM25 e posição dessas palavras no texto do jogo

![Contribuição de cada palavra para a pontuação.](../figuras/web/03_detalhes_jogo.png)

Fonte: elaborado pelos autores.

## Referências desta seção

CHEN, Jianlv *et al.* **M3-Embedding**: multi-linguality, multi-functionality, multi-granularity text embeddings through self-knowledge distillation. arXiv, 2024. DOI: 10.48550/arXiv.2402.03216. Disponível em: https://arxiv.org/abs/2402.03216. Acesso em: 26 nov. 2026.

CORMACK, Gordon V.; CLARKE, Charles L. A.; BÜTTCHER, Stefan. Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *In*: INTERNATIONAL ACM SIGIR CONFERENCE ON RESEARCH AND DEVELOPMENT IN INFORMATION RETRIEVAL, 32., 2009, Boston. **Proceedings** [...]. New York: ACM, 2009. p. 758-759. DOI: 10.1145/1571941.1572114. Disponível em: https://doi.org/10.1145/1571941.1572114. Acesso em: 26 nov. 2026.

PEDREGOSA, Fabian *et al.* Scikit-learn: machine learning in Python. **Journal of Machine Learning Research**, v. 12, p. 2825-2830, 2011. Disponível em: https://jmlr.org/papers/v12/pedregosa11a.html. Acesso em: 26 nov. 2026.

ROBERTSON, Stephen; ZARAGOZA, Hugo. The probabilistic relevance framework: BM25 and beyond. **Foundations and Trends in Information Retrieval**, v. 3, n. 4, p. 333-389, 2009. DOI: 10.1561/1500000019. Disponível em: https://doi.org/10.1561/1500000019. Acesso em: 26 nov. 2026.
