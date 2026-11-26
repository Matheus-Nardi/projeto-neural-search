# Guia de métricas: como ler e saber se é bom

Material de estudo da dupla. Os exemplos são **inventados**; nenhum é resultado do experimento.

## Antes de tudo: bom em relação a quê?

Não existe um valor "bom" universal. Um Recall@10 de 0,10 pode ser ótimo em um problema e ruim em outro. Compare sempre, nesta ordem:

1. **Com o acaso.** Sorteando K jogos entre cerca de 46,5 mil, com um correto:

   | K | Recall@K ao acaso |
   |---|---|
   | 5 | 0,011% |
   | 10 | 0,022% |
   | 20 | 0,043% |
   | 100 | 0,215% |

2. **Com o *baseline* de popularidade.** Um método que lê a consulta precisa superar quem a ignora.
3. **Com o melhor método léxico (BM25).** É a régua para dizer se a busca neural vale o custo.

Só compare números com o **mesmo conjunto de consultas, o mesmo catálogo e o mesmo K**.

## Recuperação e ranking

Cada consulta tem **um** jogo correto. Quanto maior, melhor; todas vão de 0 a 1.

| Métrica | Pergunta que responde | Como ler 0,30 |
|---|---|---|
| **Recall@K** (= HitRate@K) | o jogo correto apareceu no top K? | em 30% das consultas, apareceu |
| **MRR@K** | quão no alto apareceu? Vale 1/posição | média de 1/posição; **não** é percentual de acertos |
| **NDCG@K** | quão no alto apareceu? Vale 1/log₂(posição + 1) | nota de ordenação; **não** é percentual de acertos |

Fora do top K, as três valem 0.

| Posição do jogo correto | MRR | NDCG |
|---|---|---|
| 1 | 1,00 | 1,00 |
| 2 | 0,50 | 0,63 |
| 3 | 0,33 | 0,50 |
| 5 | 0,20 | 0,39 |
| 10 | 0,10 | 0,29 |

### Exemplo com 5 consultas (K = 10)

Posições do jogo correto: 1ª, 3ª, 12ª, não encontrado e 7ª.

- Recall@10 = 3 acertos / 5 = **0,60**
- MRR@10 = (1 + 0,333 + 0 + 0 + 0,143) / 5 = **0,295**
- NDCG@10 = (1 + 0,5 + 0 + 0 + 0,333) / 5 = **0,367**

### Leituras combinadas

| Observação | Diagnóstico provável |
|---|---|
| Recall@100 baixo | a geração de candidatos não acha o jogo; reordenar não resolve |
| Recall@100 alto e NDCG@10 baixo | acha o jogo, mas ordena mal; é onde um ranqueador ajudaria |
| Recall@K sobe quando K aumenta | esperado; ele nunca diminui |

## Qualidade da lista

Não medem acerto. **Maior não é automaticamente melhor**: leia junto com o Recall.

| Métrica | O que mede | Alto | Baixo |
|---|---|---|---|
| **Cobertura@K** (0 a 1) | parte do catálogo que aparece em alguma lista | usa muitos jogos | repete sempre os mesmos |
| **Novidade@K** (sem teto fixo) | −log₂ da popularidade: quão pouco conhecidos são os jogos | mostra a cauda longa | mostra os mais populares |
| **Diversidade@K** (0 a 1 com TF-IDF) | 1 − similaridade média entre os jogos da lista | jogos com textos diferentes | jogos parecidos |

- A cobertura cresce com K e com o número de consultas.
- Novidade alta com Recall quase zero indica lista irrelevante.
- Na busca, diversidade baixa pode ser correta se o pedido for específico.
- Novidade: p(i) = (reviews do jogo no treino + 1) / (total de reviews no treino + total de jogos). O "+1" evita log de zero em jogos novos.
- Diversidade: média de 1 − cosseno entre todos os pares da lista, com vetores TF-IDF do catálogo. Fórmulas e exemplo completo em `notas/T03.md`.

## Busca aproximada (ANN)

| Métrica | O que mede | Como ler |
|---|---|---|
| **ANN Recall@K** | parte do top K da busca exata que a busca aproximada reproduz | 1,0 é igual à exata; como referência prática, 0,95 ou mais costuma ser considerado bom |
| **Latência p50** | metade das consultas termina nesse tempo | caso típico; menor é melhor |
| **Latência p95** | 95% terminam nesse tempo | caso lento; menor é melhor |

⚠️ **ANN Recall não é o Recall@K de recomendação.** O primeiro compara com a busca exata; o segundo, com o jogo que a pessoa avaliou. Um índice pode ter ANN Recall 1,0 e o modelo continuar errando.

O ganho só se avalia em par: quanto de ANN Recall se perde para quanto tempo se ganha. Como referência de interface, respostas em até cerca de 100 ms parecem imediatas.

## Dá para confiar?

- **Intervalo de confiança de 95%:** faixa de incerteza da média. Em "0,30 [0,29; 0,31]", a incerteza é pequena.
- Intervalos **sem sobreposição** indicam diferença que dificilmente é acaso. Com sobreposição, não dá para concluir só por eles.
- Diferença real pode ser pequena demais para importar: informe também o tamanho do ganho.
- **Segmentos:** compare com e sem título na consulta, e item novo contra conhecido. Se o ganho só existe quando o título aparece, ele é frágil.
- Valor alto demais é motivo para **procurar vazamento** antes de comemorar.

## Classificação (usada na exploração)

Vale para o classificador de jogo/não jogo do diário, não para a busca.

| Métrica | Pergunta |
|---|---|
| **Acurácia** | quantas decisões foram certas, no total? |
| **Precisão** | do que foi marcado como jogo, quanto era jogo? |
| **Recall** | dos jogos reais, quantos foram encontrados? |

A acurácia pode esconder um desequilíbrio entre os dois tipos de erro, como o diário registrou.

## Métricas principais (decididas em 26/11, por enquanto)

**Recall@100** para geração de candidatos e **NDCG@10** para ranking; as demais são de apoio. Uma troca só com justificativa registrada e antes de olhar o teste. *(seções 5 e 7)*
