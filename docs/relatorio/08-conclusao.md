# 8 Conclusão

> **Status:** rascunho de 02/12, a revisar pela dupla.

**Pergunta base:** como escolher poucos itens relevantes num catálogo enorme, rápido o bastante para o usuário não esperar?

Para a busca de jogos a partir do texto de uma avaliação, a resposta deste trabalho tem duas partes.

**Relevância.** A busca neural recupera itens mais relevantes que as alternativas simples, mas **só depois de ajustada ao domínio**. Pronto para uso, o BGE-M3 perde para o BM25 (Recall@100 de 0,329 contra 0,396 no teste). Ajustado com avaliações do passado, ele chega a 0,620 de Recall@100 e 0,287 de NDCG@10, inclusive em jogos lançados depois do treino (0,633). O ganho vem de ligar a linguagem de quem avalia à linguagem do catálogo, e aparece justamente quando a avaliação não repete as palavras da descrição. Alternativas mais caras ou mais complexas (avaliações no texto do item, fusão com o BM25, popularidade, um *reranker*) não superaram o modelo ajustado sozinho no topo da lista.

**Velocidade.** Neste catálogo, de 46,5 mil jogos, a busca exata leva 16 ms por consulta; um índice HNSW reduz para 0,7 ms com perda desprezível de relevância (0,004 de Recall@100). A busca aproximada torna-se indispensável quando o catálogo cresce para milhões de itens.

**Confiabilidade.** Os números vêm de divisão temporal, teste avaliado uma única vez com métodos fixados antes, e se repetem entre validação e teste. As principais ressalvas são o item único de relevância por consulta, o viés de métodos baseados em histórico contra jogos novos e um item sem texto que domina listas do modelo neural (seção 7).

**Recomendação:** BGE-M3 ajustado como geração de candidatos, com índice HNSW, sem popularidade na ordenação; a combinação com o *reranker* ajustado é candidata a um teste A/B.
