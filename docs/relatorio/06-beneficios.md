# 6 Benefícios: o que explica o ganho

> **Status:** versão enxuta de 03/12, aprovada por Matheus e aplicada no Google Docs (Figura 9 a inserir). Rascunho longo de Italo: `git show 47242b0:docs/relatorio/06-beneficios.md`.
> **Origem dos números:** `docs/diario-exploracao.md` (01/12, palavras em comum), `docs/notas/I03b.md` (palavras apagadas) e `docs/notas/T11-teste.md` (teste). Os tamanhos dos grupos e os valores do BM25 na Figura 9 foram recalculados aqui e conferem.

Esta seção explica de onde vem a vantagem do neural ajustado. As análises por grupo usam a validação, e os ganhos de cada mudança vêm do teste.

## 6.1 Onde está o ganho?

O BM25 só encontra um jogo quando a consulta repete palavras do texto dele. A Figura 9 separa as buscas pelas palavras que a avaliação e o texto do jogo correto têm em comum, sem contar as *stopwords*. Palavra rara é a que aparece em até 1% dos jogos.

**Figura 9** — Porcentagem das buscas da validação em que o jogo correto aparece entre os 100 primeiros resultados, conforme as palavras em comum entre a avaliação e o texto do jogo

![Recall@100 por palavras em comum.](../figuras/relatorio/palavras_em_comum.png)

Fonte: elaborado pelos autores. O grupo intermediário, com 1 ou 2 palavras raras em comum (5.142 buscas), não é mostrado.

Quando a avaliação repete várias palavras raras do texto do jogo, o BM25 já resolve, e o ajuste quase não acrescenta. A diferença aparece quando faltam essas palavras, situação de mais da metade das buscas da validação (56%): com apenas palavras frequentes em comum, o neural ajustado acerta 45 em cada 100 buscas, e o BM25, 8. O neural original também falha nesses casos. Portanto, usar *embeddings* não basta: o ganho vem do ajuste.

O neural ajustado, porém, não dispensa as palavras exatas. Em uma amostra de 3.000 consultas da validação, apagar da avaliação todas as palavras em comum com o texto do jogo reduziu o acerto de 62 para 34 em cada 100 buscas.

## 6.2 Outro caminho daria o mesmo ganho?

Foram testadas três alternativas mais simples para melhorar a busca. No teste, nenhuma se aproximou do ajuste fino, que levou o modelo neural de 33 para 62 acertos em cada 100 buscas (+29):

a) **ensinar ao BM25 o peso de cada palavra**, com os mesmos pares do ajuste fino: +2 acertos em cada 100 buscas. O método aprende que *great* informa pouco, mas continua sem ligar palavras diferentes de sentido próximo;

b) **acrescentar até 10 avaliações ao texto do jogo:** +4 no BM25, que ganha vocabulário, e nenhum ganho no neural ajustado, que já aprendeu com as avaliações no treino; e

c) **combinar o neural ajustado com outras listas:** de +1 a +2, com piora na ordem dos 10 primeiros (ver seção 5).

## 6.3 O que explica o ganho

O benefício vem de **aprender a relação entre a linguagem de quem joga e a linguagem da loja**. Como essa relação vale para qualquer jogo com texto, e não apenas para os já avaliados, o neural ajustado também funciona nos jogos novos (ver Figura 8).
