# 7 Ameaças à validade e proposta de teste A/B

> **Status:** rascunho de 02/12, a revisar pela dupla. Complementa os pontos já citados nas seções 2 e 3.

## 7.1 Os resultados podem estar inflados?

**Reuso da validação.** Mais de 80 variações e as rodadas do ajuste fino foram escolhidas na mesma validação, o que torna os números de validação levemente otimistas. **Mitigação:** a lista de métodos do teste foi fixada antes de ler o teste, e o teste foi avaliado uma única vez. A validação previu bem o teste (modelo ajustado 0,629 → 0,620; BM25 0,381 → 0,396), apesar de o teste começar 11 meses depois do treino.

**Vazamento temporal.** O ajuste, as avaliações acrescentadas ao texto e a popularidade usam só dados anteriores ao fim do treino. Não se sabe com que textos o BGE-M3 foi pré-treinado; avaliações públicas da Amazon podem estar entre eles. O efeito, se existir, beneficiaria também o modelo sem ajuste, que perde para o BM25.

**Um único item relevante por consulta.** A relevância é o jogo que o usuário avaliou. Outros jogos adequados à mesma avaliação (outra edição, outro jogo do gênero) contam como erro. As métricas absolutas são, portanto, um limite inferior; a comparação entre métodos é feita com o mesmo critério.

**Avaliação não é busca.** A consulta é o texto da avaliação, mais longo e opinativo que uma busca digitada. Em 3,1% das consultas da validação o título do jogo aparece no texto; apagá-lo derruba o Recall@100 do BM25 nesse grupo de 0,888 para 0,386 (modo "sem cola", seção 3).

## 7.2 Viés e segmentos

**Jogos novos × conhecidos.** O teste tem 52% de jogos novos, contra 37% na validação. Popularidade e avaliações no texto favorecem os conhecidos e prejudicam os novos (híbrido com popularidade: conhecidos 0,679, novos 0,597). Por isso, todos os resultados são reportados por segmento, e o método recomendado não usa popularidade.

**Item sem texto ("hubness").** Um jogo sem título, *features* nem descrição (`B00GQFXGDG`) aparece em 1º lugar em 31% das buscas do modelo ajustado na validação: um vetor genérico fica perto de todas as avaliações vagas. Ele foi mantido na avaliação, porque filtrá-lo depois de ver a validação alteraria o método, e fica oculto apenas na demonstração. Retirá-lo elevaria o NDCG@10 da validação de 0,289 para 0,294.

**Itens que não são jogos.** O catálogo contém itens suspeitos (livros, acessórios), marcados na demonstração; não foram removidos da avaliação.

## 7.3 Limites do experimento

- **Assimetria de texto:** o modelo neural corta os textos em 2.048 *tokens* (0,86% dos jogos); os léxicos usam o texto inteiro.
- **Rodada final com três mudanças:** a rodada adotada mudou ao mesmo tempo os negativos, a taxa de aprendizado e o número de épocas; o efeito isolado de cada um não foi medido.
- **Reranker:** avaliado numa amostra de 2.000 consultas da validação que **contém inteiramente** as 1.000 consultas usadas para escolher o seu ponto de parada, e o peso da combinação com o modelo ajustado foi escolhido na metade mais antiga dessa mesma amostra. Os números do *reranker* tendem, portanto, a ser otimistas; mesmo assim, sozinho ele não superou o modelo ajustado. O treino foi interrompido em 2/3 da época por regra definida antes.
- **Latência:** medida numa única máquina, com outros processos em execução; não inclui a vetorização da consulta.

## 7.4 Proposta de teste A/B

A avaliação offline não mede o que importa ao negócio: se o usuário encontra e compra o jogo. A validação sugeriu um ganho que o teste offline não pôde confirmar: combinar a ordem do modelo ajustado (70%) com a do *reranker* ajustado (30%) eleva o NDCG@10 de 0,304 para 0,319 (IC de 95% da diferença: +0,008 a +0,021; estimativa otimista, ver 7.3), sobretudo nos jogos novos (0,269 → 0,299). Como essa combinação não estava na lista fixada, propõe-se testá-la com usuários:

| Item | Proposta |
|---|---|
| Controle (A) | busca pelo modelo ajustado, índice HNSW |
| Tratamento (B) | mesma busca, com os 100 candidatos reordenados pela combinação com o *reranker* |
| Unidade de sorteio | usuário (não sessão), 50% para cada grupo |
| Métrica principal | taxa de clique em um dos 10 primeiros resultados |
| Métricas secundárias | conversão (compra), posição do primeiro clique, buscas sem clique |
| Métricas de proteção | latência p95 (o *reranker* acrescenta ~100 pares por busca), cliques em jogos novos |
| Segmentos | jogos novos × conhecidos; consultas curtas × longas |
| Duração | ao menos duas semanas completas, para cobrir dias úteis e fim de semana |
| Decisão | adotar B só se a métrica principal melhorar com IC acima de zero e a latência p95 continuar aceitável |

Fonte: elaborado pelos autores.
