# 6 Benefícios: o que explica o ganho

> **Status:** rascunho de 02/12, a revisar pela dupla.
> **Origem dos números:** validação (`artefatos/variacoes/rodadas.csv`, `sem_termos/fatias.csv`, `notas/I03.md`, `notas/I03b.md`) e teste (`notas/T11-teste.md`).

O modelo ajustado supera o BM25 em 0,224 de Recall@100 no teste (seção 5). Esta seção separa as hipóteses para esse ganho.

## 6.1 Não é o modelo em si, é o ajuste

O BGE-M3 sem ajuste perde para o BM25 (0,329 contra 0,396 no teste). O ganho aparece com o ajuste fino (Tabela 12, seção 3): 0,300 → 0,518 já na primeira rodada, chegando a 0,629 na validação. Um modelo genérico aproxima textos de **sentido** parecido, mas avaliação e descrição de produto são **tipos** de texto diferentes; o ajuste ensina a ligar "o que o jogador conta" a "como a loja descreve o jogo".

## 6.2 O ganho está onde falta a palavra em comum

**Tabela 16** — Recall@100 por quantidade de palavras em comum entre a avaliação e os metadados do jogo certo (validação)

| Fatia | Consultas | BM25 | BGE-M3 sem ajuste | BGE-M3 ajustado |
|---|---:|---:|---:|---:|
| Nenhuma palavra de conteúdo em comum | 1.625 | 0,000 | 0,017 | **0,219** |
| Só palavras comuns em comum | 6.583 | 0,081 | 0,101 | **0,447** |
| 3 ou mais palavras raras em comum | 1.245 | 0,976 | 0,871 | 0,990 |

Fonte: elaborado pelos autores.

Quando a avaliação usa as mesmas palavras raras da descrição, todos os métodos acertam. O ganho do modelo ajustado vem das avaliações que descrevem o jogo com outras palavras. Apagando da avaliação toda palavra compartilhada com os metadados, o ajustado cai de 0,623 para 0,335 e o BM25 com todas as avaliações, de 0,484 para 0,164: a vantagem do neural **aumenta** sem o termo exato (+0,139 → +0,171), mas ele também se apoia nele.

## 6.3 Um método léxico não consegue aprender o mesmo

O "ajuste fino" possível num método léxico é dar um peso aprendido a cada palavra, treinado com os mesmos pares (avaliação → jogo). Ele rende +0,019 de Recall@100 no teste, contra +0,291 do ajuste no BGE-M3 (0,329 → 0,620). Os pesos que mais caem são palavras de opinião ("really", "great", "good"); os que mais sobem, palavras que descrevem o jogo. Reponderar palavras não liga *farming* a *harvest* nem *play with friends* a *co-op*: essa é a parte que só a representação densa aprende.

## 6.4 Acrescentar avaliações ao texto do jogo ajuda o BM25, não o neural

Colocar até 10 avaliações do treino no texto do jogo eleva o BM25 em 0,044 no teste, mas não ajuda o modelo ajustado (0,620 → 0,615) e prejudica o sem ajuste (0,329 → 0,294). O ajuste já transferiu para o modelo o "jeito de avaliação"; para o BM25, as avaliações trazem o vocabulário que faltava. Em todos os métodos, o efeito se concentra nos jogos conhecidos, porque os novos não têm avaliações no treino.

## 6.5 Combinar métodos acrescenta pouco depois do ajuste

Na grade de 24 híbridos (4 versões do BM25 × 6 do modelo neural, validação), a fusão eleva o modelo sem ajuste de 0,300 para até 0,458 (é praticamente o BM25 fazendo o trabalho) e o ajustado no máximo em 0,004. No teste, o híbrido amplia o top 100 em 0,008, mas piora o NDCG@10. O *reranker* ajustado melhora muito os métodos fracos (BM25: NDCG@10 0,138 → 0,228), mas não o ajustado (0,304 → 0,273); só a combinação das duas ordens dá +0,015 na validação (seção 7).

## 6.6 Síntese

O benefício da busca neural, neste caso, vem de **aprender a relação entre a linguagem de quem avalia e a linguagem do catálogo**. Ele não vem do tamanho do modelo (o *reranker*, mais caro, não supera o bi-encoder ajustado), nem de mais texto no item (as avaliações não ajudam o ajustado), nem da fusão com o BM25. É esse aprendizado que permite acertar quando a avaliação não repete as palavras da descrição e que mantém o desempenho em jogos novos (0,633 no teste).
