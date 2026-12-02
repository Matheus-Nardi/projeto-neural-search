# I03 — Descrição e resultado de cada rodada (gerado por `python -m scripts.gerar_nota_variacoes`)

Validação, 14.595 consultas. Como ler e as conclusões: `I03.md`. R@K = Recall@K; Δ = diferença pareada contra a rodada pai.

### Popularidade

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| P0 | total (oficial) | início | conta todas as reviews do treino | não usa o texto | — |
| P1 | últimos 30 dias | P0 | conta só os 30 dias finais do treino | não usa o texto | — |
| P2 | últimos 90 dias | P0 | conta só os 90 dias finais do treino | não usa o texto | — |
| P3 | últimos 365 dias | P0 | conta só os 365 dias finais do treino | não usa o texto | — |
| P4 | últimos 730 dias | P0 | conta só os 730 dias finais do treino | não usa o texto | — |
| P5 | decaimento no tempo | P0 | cada review vale metade a cada `meia` dias | não usa o texto | meia 15 (6 testadas) |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| P0 | 0,012 | 0,060 | 0,005 | 0,003 | 0,000 | 0,095 | 0,045 | 0,000 | 0,963 | 7,94 | — | — | Piso: ignora a consulta e mostra os mesmos 100 jogos a todos. |
| P1 | 0,043 | 0,170 | 0,020 | 0,013 | 0,000 | 0,269 | 0,129 | 0,000 | 0,960 | 11,70 | +0,110 [+0,104; +0,116] | +0,015 [+0,013; +0,017] | Quase triplica o Recall@100: o que vende no fim do treino continua vendendo logo depois. |
| P2 | 0,043 | 0,159 | 0,021 | 0,014 | 0,000 | 0,252 | 0,121 | 0,000 | 0,959 | 11,71 | +0,099 [+0,094; +0,105] | +0,015 [+0,013; +0,017] | Perde em Recall@100 para 30 dias e empata em NDCG@10. |
| P3 | 0,038 | 0,150 | 0,016 | 0,009 | 0,000 | 0,237 | 0,113 | 0,000 | 0,962 | 10,48 | +0,090 [+0,085; +0,096] | +0,011 [+0,009; +0,012] | A janela maior volta a misturar jogos antigos. |
| P4 | 0,023 | 0,126 | 0,012 | 0,008 | 0,000 | 0,200 | 0,096 | 0,000 | 0,974 | 9,64 | +0,066 [+0,062; +0,071] | +0,006 [+0,005; +0,008] | Idem, pior. |
| P5 | 0,036 | 0,172 | 0,018 | 0,013 | 0,000 | 0,272 | 0,130 | 0,000 | 0,948 | 11,96 | +0,112 [+0,106; +0,118] | +0,013 [+0,011; +0,015] | Melhor popularidade em Recall@100 (meia-vida de 15 dias), mas os 30 dias têm NDCG@10 maior. Nenhuma acha jogo novo. |

### TF-IDF

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| T0 | oficial | início | uni e bigramas, 318 stopwords, max_df 0,3 (T02) | metadados (título + features + descrição) | — |
| T1 | + 10 reviews | T0 | texto do jogo | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |
| T2 | + 10 reviews, reajustado | T1 | `max_df` e `sub_doc` | metadados + até 10 reviews (180.013 no total, 500 caracteres) | max_df 0,3, sub_doc False (10 testadas) |
| T3 | + todas as reviews | T0 | texto do jogo (termos em 2+ jogos, por memória) | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | — |
| T4 | + todas, reajustado | T3 | `max_df` e `sub_doc` | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | max_df 0,3, sub_doc False (10 testadas) |
| T5 | + popularidade recente | T0 | score × (1 + alfa·ln(1 + reviews dos últimos dias)) | metadados (título + features + descrição) | dias 90, alfa 0,8 (12 testadas; borda: alfa) |
| T6 | + todas + popularidade | T4 | popularidade recente sobre a melhor T4 | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | dias 90, alfa 0,4 (12 testadas) |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T0 | 0,165 | 0,360 | 0,099 | 0,079 | 0,412 | 0,330 | 0,373 | 0,525 | 0,731 | 17,86 | — | — | Reproduz o oficial (0,3600 / 0,0991). |
| T1 | 0,207 | 0,428 | 0,130 | 0,107 | 0,404 | 0,442 | 0,422 | 0,599 | 0,785 | 17,22 | +0,068 [+0,063; +0,072] | +0,031 [+0,028; +0,034] | Reproduz a T15b. Ganha nos conhecidos, perde um pouco nos novos. |
| T2 | 0,207 | 0,428 | 0,130 | 0,107 | 0,404 | 0,442 | 0,422 | 0,599 | 0,785 | 17,22 | +0,000 [+0,000; +0,000] | +0,000 [+0,000; +0,000] | A grade devolve o ajuste oficial: nada a ganhar. |
| T3 | 0,249 | 0,466 | 0,165 | 0,139 | 0,367 | 0,524 | 0,442 | 0,536 | 0,817 | 15,54 | +0,106 [+0,100; +0,112] | +0,066 [+0,062; +0,070] | Mais reviews, mais ganho nos conhecidos (0,330 → 0,524) e mais perda nos novos (0,412 → 0,367). |
| T4 | 0,249 | 0,466 | 0,165 | 0,139 | 0,367 | 0,524 | 0,442 | 0,536 | 0,817 | 15,54 | +0,000 [+0,000; +0,000] | +0,000 [+0,000; +0,000] | A grade devolve o ajuste oficial. |
| T5 | 0,223 | 0,417 | 0,150 | 0,128 | 0,368 | 0,446 | 0,406 | 0,340 | 0,799 | 15,16 | +0,057 [+0,053; +0,062] | +0,051 [+0,047; +0,055] | Popularidade ajuda nos conhecidos e prejudica os novos; `alfa` na borda. |
| T6 | 0,292 | 0,496 | 0,208 | 0,182 | 0,320 | 0,599 | 0,454 | 0,383 | 0,850 | 13,65 | +0,030 [+0,025; +0,035] | +0,043 [+0,040; +0,046] | Melhor TF-IDF. |

### BM25

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| B0 | padrão da biblioteca | início | 33 stopwords, k1 1,5, b 0,75, sem IDF na consulta | metadados (título + features + descrição) | — |
| B1 | oficial | B0 | 318 stopwords, k1 4, b 0,6, IDF na consulta (T02) | metadados (título + features + descrição) | — |
| B2 | sem plural (S-stemmer) | B1 | 'games' e 'game' viram a mesma palavra | metadados (título + features + descrição) | k1 4,0, b 0,6 |
| B3 | + bigramas | B1 | soma w × BM25 dos pares de palavras | metadados (título + features + descrição) | w 0,5 (5 testadas) |
| B4 | peso por palavra aprendido | B1 | pesos treinados nos pares da F (época escolhida em A) | metadados (título + features + descrição) | epoca 1 (3 testadas; borda: epoca) |
| B5 | + popularidade recente | B1 | score × (1 + alfa·ln(1 + reviews dos últimos dias)) | metadados (título + features + descrição) | dias 90, alfa 0,8 (12 testadas; borda: alfa) |
| B6 | + 10 reviews (T15b) | B1 | texto do jogo | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |
| B7 | + 10 reviews, reajustado | B6 | `k1` e `b` | metadados + até 10 reviews (180.013 no total, 500 caracteres) | k1 4,0, b 0,4 (20 testadas; borda: b) |
| B8 | + 10 reviews em campo separado | B7 | BM25F: reviews com peso e normalização próprios | metadados + até 10 reviews (180.013 no total, 500 caracteres) | k1 8,0, w 1,0, br 0,3 (48 testadas; borda: br,w) |
| B9 | + as reviews da F, reajustado | B7 | texto do jogo: mesma informação que a F viu | metadados + até 50 reviews nota 4-5 (as 301.799 da rodada F), inteiras | k1 8,0, b 0,6 (20 testadas) |
| B10 | + todas, sem reajuste | B6 | texto do jogo | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | — |
| B11 | + todas, reajustado | B10 | `k1` e `b` | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | k1 8,0, b 0,8 (20 testadas) |
| B12 | + todas nota 4-5, reajustado | B11 | tira as reviews de nota 1 a 3 | metadados + todas as reviews do treino nota 4-5, inteiras | k1 8,0, b 0,8 (20 testadas) |
| B13 | + todas em campo separado | B11 | BM25F | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | k1 4,0, w 0,25, br 0,6 (48 testadas) |
| B14 | + todas + peso aprendido | B11 | pesos por palavra da B4 | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | epoca 1 (3 testadas; borda: epoca) |
| B15 | + todas + popularidade | B11 | popularidade recente | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | dias 30, alfa 0,4 (12 testadas; borda: dias) |
| B16 | + todas + peso aprendido + popularidade | B15 | pesos por palavra da B4 | metadados + todas as 849.526 reviews do treino com 100+ caracteres, inteiras | dias 90, alfa 0,4 (12 testadas) |
| B17 | + 10 reviews + peso aprendido | B6 | pesos por palavra da B4 (02/12) | metadados + até 10 reviews (180.013 no total, 500 caracteres) | epoca 1 (3 testadas; borda: epoca) |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| B0 | 0,143 | 0,263 | 0,093 | 0,078 | 0,279 | 0,254 | 0,267 | 0,449 | 0,840 | 17,13 | — | — | Sem ajuste, o BM25 perde do TF-IDF e do BGE-M3 base. |
| B1 | 0,209 | 0,381 | 0,132 | 0,108 | 0,428 | 0,353 | 0,392 | 0,557 | 0,775 | 17,57 | +0,118 [+0,112; +0,123] | +0,038 [+0,035; +0,041] | Reproduz o oficial (0,3808 / 0,1315). Ajustar o BM25 rendeu +0,118. |
| B2 | 0,207 | 0,380 | 0,131 | 0,108 | 0,424 | 0,355 | 0,391 | 0,551 | 0,776 | 17,55 | −0,000 [−0,003; +0,003] | −0,000 [−0,002; +0,001] | Sem efeito (IC inclui zero). |
| B3 | 0,217 | 0,389 | 0,137 | 0,113 | 0,439 | 0,360 | 0,401 | 0,591 | 0,781 | 17,58 | +0,008 [+0,006; +0,011] | +0,006 [+0,004; +0,008] | Ganho pequeno; nomes compostos passam a contar. |
| B4 | 0,227 | 0,404 | 0,143 | 0,117 | 0,448 | 0,379 | 0,415 | 0,599 | 0,746 | 17,37 | +0,024 [+0,019; +0,028] | +0,011 [+0,009; +0,013] | É o 'fine-tuning' do BM25: +0,024, nos conhecidos e nos novos. Único reforço léxico, com a B3, que também ajuda os novos. |
| B5 | 0,242 | 0,427 | 0,165 | 0,141 | 0,355 | 0,469 | 0,410 | 0,245 | 0,862 | 13,91 | +0,046 [+0,041; +0,051] | +0,034 [+0,029; +0,038] | Troca jogos novos por conhecidos; `alfa` na borda. |
| B6 | 0,253 | 0,449 | 0,166 | 0,139 | 0,411 | 0,471 | 0,440 | 0,665 | 0,812 | 16,67 | +0,068 [+0,063; +0,073] | +0,034 [+0,031; +0,037] | Reproduz a T15b (0,4490 / 0,1658). |
| B7 | 0,251 | 0,449 | 0,166 | 0,139 | 0,392 | 0,483 | 0,435 | 0,586 | 0,815 | 16,05 | +0,000 [−0,002; +0,003] | −0,000 [−0,002; +0,001] | Reajustar não muda nada (IC inclui zero). |
| B8 | 0,234 | 0,439 | 0,155 | 0,130 | 0,359 | 0,487 | 0,420 | 0,537 | 0,805 | 15,64 | −0,010 [−0,013; −0,007] | −0,011 [−0,013; −0,009] | Separar os campos piora. |
| B9 | 0,271 | 0,479 | 0,179 | 0,151 | 0,393 | 0,528 | 0,458 | 0,557 | 0,807 | 15,79 | +0,029 [+0,025; +0,033] | +0,013 [+0,011; +0,016] | Com as mesmas reviews que a F usou, +0,029 sobre as 10 reviews. É a comparação mais justa em informação. |
| B10 | 0,290 | 0,468 | 0,203 | 0,176 | 0,310 | 0,560 | 0,430 | 0,456 | 0,847 | 14,30 | +0,019 [+0,013; +0,024] | +0,037 [+0,033; +0,041] | Todas as reviews com os parâmetros oficiais: sobe nos conhecidos, despenca nos novos (0,411 → 0,310). |
| B11 | 0,288 | 0,489 | 0,196 | 0,167 | 0,387 | 0,548 | 0,464 | 0,609 | 0,820 | 15,84 | +0,021 [+0,017; +0,025] | −0,008 [−0,010; −0,005] | O reajuste devolve os novos (0,310 → 0,387). Melhor BM25 só com texto. |
| B12 | 0,287 | 0,485 | 0,193 | 0,164 | 0,401 | 0,534 | 0,465 | 0,619 | 0,813 | 16,08 | −0,003 [−0,006; −0,001] | −0,002 [−0,004; −0,000] | Tirar as notas 1 a 3 perde um pouco no geral e ajuda os novos. |
| B13 | 0,277 | 0,479 | 0,191 | 0,164 | 0,356 | 0,550 | 0,449 | 0,482 | 0,807 | 14,64 | −0,010 [−0,013; −0,007] | −0,004 [−0,007; −0,002] | Separar os campos piora de novo. |
| B14 | 0,285 | 0,489 | 0,191 | 0,162 | 0,421 | 0,530 | 0,473 | 0,617 | 0,805 | 16,34 | +0,001 [−0,003; +0,005] | −0,005 [−0,007; −0,002] | Recall@100 igual; melhora os novos e piora os conhecidos. |
| B15 | 0,335 | 0,524 | 0,240 | 0,210 | 0,355 | 0,622 | 0,483 | 0,443 | 0,858 | 14,03 | +0,035 [+0,031; +0,039] | +0,044 [+0,040; +0,048] | Popularidade rende +0,035 no geral e tira 0,032 dos novos. |
| B16 | 0,336 | 0,531 | 0,240 | 0,210 | 0,364 | 0,629 | 0,491 | 0,379 | 0,857 | 13,96 | +0,008 [+0,004; +0,012] | +0,000 [−0,002; +0,003] | Melhor BM25 de todos. |
| B17 | 0,258 | 0,454 | 0,169 | 0,141 | 0,434 | 0,465 | 0,449 | 0,648 | 0,788 | 16,92 | +0,005 [+0,000; +0,009] | +0,003 [+0,001; +0,005] |  |

### BGE-M3

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| N0 | base | início | sem ajuste | metadados (título + features + descrição) | — |
| N1 | base + 10 reviews | N0 | texto do jogo | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |
| N2 | base + popularidade | N0 | cosseno + alfa·ln(1 + reviews dos últimos dias) | metadados (título + features + descrição) | dias 90, alfa 0,04 (15 testadas; borda: alfa) |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| N0 | 0,168 | 0,300 | 0,110 | 0,093 | 0,294 | 0,303 | 0,298 | 0,355 | 0,852 | 17,73 | — | — | Genérico, perde do BM25 ajustado. |
| N1 | 0,172 | 0,298 | 0,114 | 0,096 | 0,177 | 0,369 | 0,269 | 0,345 | 0,918 | 17,55 | −0,001 [−0,007; +0,004] | +0,003 [+0,000; +0,007] | Reviews não ajudam o modelo sem ajuste e derrubam os novos (0,294 → 0,177). |
| N2 | 0,223 | 0,387 | 0,155 | 0,134 | 0,203 | 0,494 | 0,342 | 0,120 | 0,922 | 12,72 | +0,087 [+0,081; +0,093] | +0,045 [+0,040; +0,049] | Grande ganho aparente, todo nos conhecidos; `alfa` na borda. |

### BGE-M3 ajustado

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| FT-A | rodada A | N0 | 144.258 pares (até 10 por jogo), 1 época, lr 1e-5, lote 256, escala 20, negativos só do lote | metadados (título + features + descrição) | — |
| FT-T1 | rodada T1 | FT-A | escala da perda 20 → 50 | metadados (título + features + descrição) | — |
| FT-T3 | rodada T3 | FT-T1 | só pares sem ruído (109.877) | metadados (título + features + descrição) | — |
| FT-T2 | rodada T2 | FT-T1 | + 3 negativos difíceis minerados pela A | metadados (título + features + descrição) | — |
| FT-T4 | rodada T4 | FT-T2 | lr 1e-5 → 2e-5 | metadados (título + features + descrição) | — |
| FT-T5 | rodada T5 | FT-T4 | lote 256 → 1.024 | metadados (título + features + descrição) | — |
| FT-T6 | rodada T6 | FT-T4 | 1 → 2 épocas | metadados (título + features + descrição) | — |
| FT-F | rodada F | FT-T6 | até 50 reviews por jogo (301.799 pares) | metadados (título + features + descrição) | — |
| FT-F2 | rodada F2 | FT-F | +1 época, lr 1e-5, negativos minerados pela F | metadados (título + features + descrição) | — |
| N3 | F, jogo com 10 reviews | FT-F | texto do jogo na indexação | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |
| N4 | F, jogo com 10 reviews, 4.096 tokens | N3 | limite de 2.048 → 4.096 tokens | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |
| N5 | F2, jogo com 10 reviews | FT-F2 | texto do jogo na indexação | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |
| N6 | F2 + popularidade | FT-F2 | cosseno + alfa·ln(1 + reviews dos últimos dias) | metadados (título + features + descrição) | dias 90, alfa 0,02 (15 testadas) |
| N7 | F2 com reviews + popularidade | N5 | cosseno + alfa·ln(1 + reviews dos últimos dias) | metadados + até 10 reviews (180.013 no total, 500 caracteres) | dias 30, alfa 0,04 (15 testadas; borda: alfa,dias) |
| N8 | F2, média dos dois vetores | FT-F2 | w·cosseno com reviews + (1-w)·cosseno sem reviews | os dois textos | w 0,5 (3 testadas) |
| N9 | F2_rev, jogo com 10 reviews | N5 | +1 época com reviews no texto do jogo | metadados + até 10 reviews (180.013 no total, 500 caracteres) | — |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| FT-A | 0,297 | 0,518 | 0,193 | 0,161 | 0,568 | 0,489 | 0,530 | 0,625 | 0,806 | 17,81 | +0,218 [+0,211; +0,225] | +0,083 [+0,079; +0,087] | O maior salto do projeto: +0,218. |
| FT-T1 | 0,302 | 0,521 | 0,195 | 0,163 | 0,570 | 0,492 | 0,533 | 0,614 | 0,816 | 17,89 | +0,003 [−0,000; +0,006] | +0,002 [+0,000; +0,004] | Sem diferença clara em Recall@100. |
| FT-T3 | 0,295 | 0,517 | 0,192 | 0,160 | 0,568 | 0,487 | 0,529 | 0,629 | 0,809 | 17,82 | −0,004 [−0,007; −0,001] | −0,003 [−0,005; −0,002] | Piora um pouco: descartada. |
| FT-T2 | 0,327 | 0,535 | 0,218 | 0,184 | 0,579 | 0,509 | 0,546 | 0,586 | 0,808 | 16,93 | +0,014 [+0,011; +0,017] | +0,022 [+0,020; +0,024] | Os negativos difíceis rendem mais no NDCG@10 (+0,022). |
| FT-T4 | 0,348 | 0,554 | 0,233 | 0,197 | 0,595 | 0,530 | 0,564 | 0,565 | 0,811 | 16,82 | +0,019 [+0,016; +0,022] | +0,015 [+0,013; +0,017] | Ganho claro. |
| FT-T5 | 0,324 | 0,532 | 0,215 | 0,182 | 0,575 | 0,507 | 0,543 | 0,588 | 0,808 | 16,96 | −0,022 [−0,025; −0,019] | −0,018 [−0,020; −0,015] | Piora: menos passos de treino com o mesmo dado. Descartada. |
| FT-T6 | 0,363 | 0,577 | 0,242 | 0,205 | 0,603 | 0,562 | 0,583 | 0,554 | 0,810 | 16,59 | +0,023 [+0,019; +0,026] | +0,009 [+0,007; +0,011] | Ganho claro. |
| FT-F | 0,418 | 0,621 | 0,282 | 0,240 | 0,616 | 0,624 | 0,620 | 0,466 | 0,811 | 15,56 | +0,044 [+0,040; +0,048] | +0,040 [+0,037; +0,043] | Mais dados: +0,044, quase todo nos conhecidos. |
| FT-F2 | 0,427 | 0,629 | 0,289 | 0,246 | 0,625 | 0,631 | 0,628 | 0,484 | 0,817 | 15,64 | +0,008 [+0,005; +0,011] | +0,007 [+0,005; +0,009] | Pequeno, mas o IC pareado fica acima de zero. |
| N3 | 0,412 | 0,624 | 0,280 | 0,238 | 0,625 | 0,624 | 0,625 | 0,452 | 0,838 | 16,92 | +0,003 [−0,000; +0,007] | −0,003 [−0,005; −0,000] | Recall@100 igual e NDCG@10 um pouco menor: o modelo já aprendeu o que as reviews diriam. |
| N4 | 0,412 | 0,624 | 0,280 | 0,239 | 0,625 | 0,624 | 0,624 | 0,452 | 0,837 | 16,92 | −0,000 [−0,001; +0,000] | +0,000 [−0,000; +0,001] | Dobrar o limite de tokens não muda nada. |
| N5 | 0,415 | 0,627 | 0,280 | 0,238 | 0,631 | 0,624 | 0,628 | 0,451 | 0,844 | 17,09 | −0,002 [−0,005; +0,001] | −0,009 [−0,012; −0,006] | Sem ganho (NDCG@10 cai 0,009). |
| N6 | 0,462 | 0,667 | 0,327 | 0,285 | 0,586 | 0,715 | 0,648 | 0,393 | 0,842 | 14,18 | +0,038 [+0,034; +0,043] | +0,038 [+0,034; +0,041] | Melhor modelo único em Recall@100 e NDCG@10, mas perde 0,039 nos jogos novos. |
| N7 | 0,448 | 0,665 | 0,315 | 0,273 | 0,587 | 0,710 | 0,646 | 0,367 | 0,867 | 15,32 | +0,038 [+0,034; +0,043] | +0,035 [+0,031; +0,038] | Um pouco abaixo da N6; `alfa` e `dias` na borda. |
| N8 | 0,434 | 0,636 | 0,299 | 0,257 | 0,635 | 0,636 | 0,636 | 0,486 | 0,818 | 16,30 | +0,007 [+0,004; +0,009] | +0,010 [+0,008; +0,012] | Ganha em novos e conhecidos, sem usar popularidade. Custa o dobro de vetores. |
| N9 | 0,431 | 0,630 | 0,295 | 0,253 | 0,616 | 0,639 | 0,627 | 0,534 | 0,809 | 16,24 | +0,004 [+0,000; +0,007] | +0,015 [+0,013; +0,017] |  |

### Fusão (RRF)

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| H1 | BM25 oficial + BGE-M3 base | B1 | junta as posições de B1 + N0 | o de cada método | c 10, w 0,25 (20 testadas; borda: w) |
| H2 | BM25 + 10 reviews + BGE-M3 base | B6 | junta as posições de B6 + N0 | o de cada método | c 60, w 0,5 (20 testadas) |
| H3 | F2 + BM25 oficial | FT-F2 | junta as posições de FT-F2 + B1 | o de cada método | c 60, w 0,1 (20 testadas; borda: w) |
| H4 | F2 + BM25 com todas as reviews | FT-F2 | junta as posições de FT-F2 + B11 | o de cada método | c 30, w 0,5 (20 testadas) |
| H5 | F2 + BM25 com todas + popularidade | FT-F2 | junta as posições de FT-F2 + B15 | o de cada método | c 30, w 0,5 (20 testadas) |
| H6 | F2 + F2 com 10 reviews | FT-F2 | junta as posições de FT-F2 + N5 | o de cada método | c 100, w 1,0 (20 testadas; borda: c,w) |
| H7 | F2 + F2 com 10 reviews + BM25 com todas | H6 | junta as posições de FT-F2 + N5 + B11 | o de cada método | c 60, w 0,5 (20 testadas) |
| H8 | F2 com popularidade + BM25 com todas + popularidade | N6 | junta as posições de N6 + B15 | o de cada método | c 30, w 0,5 (20 testadas) |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H1 | 0,219 | 0,392 | 0,139 | 0,115 | 0,437 | 0,366 | 0,403 | 0,559 | 0,774 | 17,56 | +0,011 [+0,009; +0,014] | +0,008 [+0,007; +0,009] | Ganho pequeno sobre o BM25. |
| H2 | 0,271 | 0,455 | 0,176 | 0,147 | 0,424 | 0,473 | 0,447 | 0,665 | 0,800 | 16,74 | +0,006 [+0,003; +0,008] | +0,010 [+0,008; +0,013] | Idem. |
| H3 | 0,432 | 0,629 | 0,293 | 0,250 | 0,625 | 0,631 | 0,628 | 0,486 | 0,810 | 15,66 | +0,000 [+0,000; +0,000] | +0,004 [+0,002; +0,006] | Não muda o Recall@100; o BM25 oficial quase não acrescenta à F2. |
| H4 | 0,431 | 0,635 | 0,298 | 0,257 | 0,621 | 0,643 | 0,632 | 0,466 | 0,810 | 15,28 | +0,006 [+0,003; +0,009] | +0,009 [+0,006; +0,012] | Pequeno ganho; perde um pouco nos novos. |
| H5 | 0,444 | 0,653 | 0,312 | 0,271 | 0,618 | 0,673 | 0,645 | 0,461 | 0,815 | 15,09 | +0,024 [+0,021; +0,027] | +0,022 [+0,019; +0,026] | A popularidade entra pelo BM25: ganha 0,024 perdendo só 0,006 nos novos. |
| H6 | 0,435 | 0,630 | 0,297 | 0,254 | 0,622 | 0,635 | 0,628 | 0,501 | 0,805 | 15,88 | +0,001 [−0,001; +0,003] | +0,008 [+0,006; +0,010] | Recall@100 igual; N8 faz o mesmo melhor. |
| H7 | 0,434 | 0,640 | 0,302 | 0,261 | 0,630 | 0,646 | 0,638 | 0,480 | 0,800 | 15,34 | +0,010 [+0,008; +0,013] | +0,005 [+0,002; +0,008] | Melhor resultado sem popularidade. |
| H8 | 0,460 | 0,673 | 0,327 | 0,285 | 0,586 | 0,723 | 0,652 | 0,362 | 0,840 | 13,74 | +0,005 [+0,003; +0,008] | +0,000 [−0,003; +0,003] | Maior Recall@100 de todos; empata com a N6 no NDCG@10. |

### Fusão (grade BM25 × neural)

| ID | Rodada | Muda em relação a | O que muda | Texto do jogo | Parâmetro escolhido |
|---|---|---|---|---|---|
| HX-B1-N0 | base + BM25 oficial | N0 | junta as posições de N0 + B1 | o de cada método | c 60, w 2,0 (25 testadas; borda: w) |
| HX-B6-N0 | base + BM25 + 10 reviews | N0 | junta as posições de N0 + B6 | o de cada método | c 60, w 2,0 (25 testadas; borda: w) |
| HX-B4-N0 | base + BM25 ajustado | N0 | junta as posições de N0 + B4 | o de cada método | c 5, w 2,0 (25 testadas; borda: c,w) |
| HX-B17-N0 | base + BM25 ajustado + 10 reviews | N0 | junta as posições de N0 + B17 | o de cada método | c 60, w 2,0 (25 testadas; borda: w) |
| HX-B1-N1 | base + reviews + BM25 oficial | N1 | junta as posições de N1 + B1 | o de cada método | c 10, w 2,0 (25 testadas; borda: w) |
| HX-B6-N1 | base + reviews + BM25 + 10 reviews | N1 | junta as posições de N1 + B6 | o de cada método | c 60, w 2,0 (25 testadas; borda: w) |
| HX-B4-N1 | base + reviews + BM25 ajustado | N1 | junta as posições de N1 + B4 | o de cada método | c 10, w 2,0 (25 testadas; borda: w) |
| HX-B17-N1 | base + reviews + BM25 ajustado + 10 reviews | N1 | junta as posições de N1 + B17 | o de cada método | c 30, w 2,0 (25 testadas; borda: w) |
| HX-B1-FT-F2 | F2 + BM25 oficial | FT-F2 | junta as posições de FT-F2 + B1 | o de cada método | c 60, w 0,1 (25 testadas; borda: w) |
| HX-B6-FT-F2 | F2 + BM25 + 10 reviews | FT-F2 | junta as posições de FT-F2 + B6 | o de cada método | c 5, w 0,1 (25 testadas; borda: c,w) |
| HX-B4-FT-F2 | F2 + BM25 ajustado | FT-F2 | junta as posições de FT-F2 + B4 | o de cada método | c 60, w 0,1 (25 testadas; borda: w) |
| HX-B17-FT-F2 | F2 + BM25 ajustado + 10 reviews | FT-F2 | junta as posições de FT-F2 + B17 | o de cada método | c 5, w 0,1 (25 testadas; borda: c,w) |
| HX-B1-N5 | F2 + reviews + BM25 oficial | N5 | junta as posições de N5 + B1 | o de cada método | c 30, w 0,25 (25 testadas) |
| HX-B6-N5 | F2 + reviews + BM25 + 10 reviews | N5 | junta as posições de N5 + B6 | o de cada método | c 30, w 0,25 (25 testadas) |
| HX-B4-N5 | F2 + reviews + BM25 ajustado | N5 | junta as posições de N5 + B4 | o de cada método | c 30, w 0,25 (25 testadas) |
| HX-B17-N5 | F2 + reviews + BM25 ajustado + 10 reviews | N5 | junta as posições de N5 + B17 | o de cada método | c 30, w 0,25 (25 testadas) |
| HX-B1-N9 | F2_rev + reviews + BM25 oficial | N9 | junta as posições de N9 + B1 | o de cada método | c 30, w 0,1 (25 testadas; borda: w) |
| HX-B6-N9 | F2_rev + reviews + BM25 + 10 reviews | N9 | junta as posições de N9 + B6 | o de cada método | c 5, w 0,1 (25 testadas; borda: c,w) |
| HX-B4-N9 | F2_rev + reviews + BM25 ajustado | N9 | junta as posições de N9 + B4 | o de cada método | c 30, w 0,25 (25 testadas) |
| HX-B17-N9 | F2_rev + reviews + BM25 ajustado + 10 reviews | N9 | junta as posições de N9 + B17 | o de cada método | c 30, w 0,25 (25 testadas) |

| ID | R@10 | R@100 | NDCG@10 | MRR@10 | R@100 novos | R@100 conhecidos | R@100 projetado no teste | Cobertura@10 | Diversidade@10 | Novidade@10 | Δ R@100 vs. pai [IC 95%] | Δ NDCG@10 vs. pai [IC 95%] | Leitura |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| HX-B1-N0 | 0,230 | 0,392 | 0,149 | 0,124 | 0,436 | 0,366 | 0,403 | 0,562 | 0,772 | 17,51 | +0,092 [+0,086; +0,098] | +0,038 [+0,035; +0,042] |  |
| HX-B6-N0 | 0,271 | 0,455 | 0,176 | 0,147 | 0,424 | 0,473 | 0,447 | 0,665 | 0,800 | 16,74 | +0,155 [+0,148; +0,162] | +0,066 [+0,062; +0,070] |  |
| HX-B4-N0 | 0,242 | 0,413 | 0,155 | 0,128 | 0,448 | 0,392 | 0,421 | 0,596 | 0,774 | 17,41 | +0,113 [+0,107; +0,119] | +0,044 [+0,041; +0,048] |  |
| HX-B17-N0 | 0,273 | 0,458 | 0,177 | 0,148 | 0,446 | 0,466 | 0,455 | 0,653 | 0,779 | 16,97 | +0,159 [+0,152; +0,166] | +0,067 [+0,063; +0,071] |  |
| HX-B1-N1 | 0,232 | 0,406 | 0,152 | 0,127 | 0,412 | 0,403 | 0,407 | 0,567 | 0,776 | 17,42 | +0,108 [+0,102; +0,113] | +0,038 [+0,034; +0,042] |  |
| HX-B6-N1 | 0,269 | 0,454 | 0,180 | 0,152 | 0,412 | 0,478 | 0,443 | 0,654 | 0,819 | 16,41 | +0,155 [+0,149; +0,162] | +0,066 [+0,062; +0,070] |  |
| HX-B4-N1 | 0,247 | 0,426 | 0,162 | 0,135 | 0,432 | 0,422 | 0,427 | 0,610 | 0,747 | 17,22 | +0,127 [+0,121; +0,134] | +0,048 [+0,044; +0,052] |  |
| HX-B17-N1 | 0,272 | 0,456 | 0,183 | 0,155 | 0,427 | 0,474 | 0,449 | 0,654 | 0,793 | 16,70 | +0,158 [+0,152; +0,165] | +0,069 [+0,065; +0,073] |  |
| HX-B1-FT-F2 | 0,432 | 0,629 | 0,293 | 0,250 | 0,625 | 0,631 | 0,628 | 0,486 | 0,810 | 15,66 | +0,000 [+0,000; +0,000] | +0,004 [+0,002; +0,006] |  |
| HX-B6-FT-F2 | 0,429 | 0,633 | 0,290 | 0,247 | 0,628 | 0,636 | 0,632 | 0,484 | 0,816 | 15,63 | +0,004 [+0,003; +0,005] | +0,001 [+0,001; +0,001] |  |
| HX-B4-FT-F2 | 0,433 | 0,629 | 0,294 | 0,251 | 0,625 | 0,631 | 0,628 | 0,487 | 0,809 | 15,66 | +0,000 [+0,000; +0,000] | +0,005 [+0,003; +0,006] |  |
| HX-B17-FT-F2 | 0,429 | 0,632 | 0,290 | 0,247 | 0,628 | 0,634 | 0,631 | 0,485 | 0,815 | 15,63 | +0,003 [+0,002; +0,004] | +0,001 [+0,001; +0,001] |  |
| HX-B1-N5 | 0,422 | 0,628 | 0,288 | 0,247 | 0,633 | 0,625 | 0,629 | 0,455 | 0,832 | 17,10 | +0,001 [+0,000; +0,002] | +0,008 [+0,006; +0,010] |  |
| HX-B6-N5 | 0,422 | 0,629 | 0,291 | 0,251 | 0,634 | 0,626 | 0,630 | 0,452 | 0,836 | 16,97 | +0,002 [+0,001; +0,003] | +0,011 [+0,009; +0,013] |  |
| HX-B4-N5 | 0,422 | 0,628 | 0,289 | 0,247 | 0,633 | 0,625 | 0,629 | 0,456 | 0,832 | 17,09 | +0,001 [+0,000; +0,002] | +0,008 [+0,006; +0,010] |  |
| HX-B17-N5 | 0,422 | 0,629 | 0,292 | 0,251 | 0,634 | 0,625 | 0,630 | 0,454 | 0,835 | 17,00 | +0,002 [+0,001; +0,003] | +0,011 [+0,009; +0,014] |  |
| HX-B1-N9 | 0,434 | 0,630 | 0,299 | 0,257 | 0,616 | 0,639 | 0,627 | 0,535 | 0,805 | 16,24 | +0,000 [+0,000; +0,000] | +0,004 [+0,003; +0,005] |  |
| HX-B6-N9 | 0,432 | 0,632 | 0,296 | 0,253 | 0,619 | 0,640 | 0,629 | 0,534 | 0,808 | 16,23 | +0,002 [+0,001; +0,003] | +0,000 [+0,000; +0,001] |  |
| HX-B4-N9 | 0,435 | 0,631 | 0,295 | 0,252 | 0,619 | 0,638 | 0,628 | 0,536 | 0,797 | 16,27 | +0,001 [−0,000; +0,002] | −0,000 [−0,002; +0,002] |  |
| HX-B17-N9 | 0,434 | 0,632 | 0,299 | 0,256 | 0,619 | 0,639 | 0,629 | 0,533 | 0,802 | 16,18 | +0,001 [+0,001; +0,002] | +0,003 [+0,001; +0,006] |  |
