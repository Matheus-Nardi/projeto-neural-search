# Plano de execução — I02 (fine-tuning do BGE-M3) e fechamento do neural

Escrito em 27/11/2026, 14:40, para continuar numa sessão nova. Achados e justificativas: `docs/notas/I02.md`.
Objetivo do Italo: **as melhores métricas possíveis**, sabendo o que ajuda e o que atrapalha. Prazo: código congelado em 02/12; entrega em 04/12.

---

## 0. Leia antes de mexer em qualquer coisa

- **Onde trabalhar:** worktree `~/orca/workspaces/projeto-neural-search/embedding-reviews`, branch `italobeckman/embedding-reviews`, já atualizado com `origin/main` (`da038e5`, fast-forward em 27/11).
- **Checkout principal** (`~/Documentos/s.i/sistemas de recomendação/a2/projeto-neural-search`): há **outra sessão** com o código do I01 **não commitado** em `src/neural/` (`vetorizar.py`, `modelo.py`, `qdrant.py`, `indexar.py`, `gerar_resultados.py`, `avaliar_sem_cola.py`) e em `docs/notas/I01.md`. **Não editar nem fazer pull ali.** `artefatos/` e `.venv` ficam lá e são compartilhados.
- **Python:** `"$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python"` (torch 2.15 cu132, sentence-transformers 6.3.0, transformers 5.24.1).
- **GPU:** RTX 3080, 10 GB. **Um trabalho de GPU por vez**: o treino usa ~6,8 GiB, e outro processo junto pode derrubá-lo.
- **Armadilhas já encontradas:**
  - o DuckDB e o pyarrow falharam com caminho absoluto com acento (`recomendação`). Passe o DataFrame (`con.register`) ou rode a partir da raiz principal com caminho relativo;
  - o zsh não separa `$var` em argumentos: use `${=var}` ou bash;
  - `pgrep -f texto` acha o próprio script que contém o texto. Espere por PID (`kill -0 PID`);
  - processos iniciados por uma sessão podem morrer com ela. Para tarefas longas, use `setsid nohup ... &`.
- **Teste:** só é tocado **uma vez**, no fim (etapa 9), com as configurações já escolhidas na validação. O `exportar.py` só gera teste com `--incluir-teste`.

## 1. Estado em 27/11, 14:40

**Rodando:**
- **Rodada A** (PID 42126): termina ~14:50. Está presa à sessão antiga; se morrer, a fila usa o melhor modelo já salvo.
- **Fila** (PID 68320, desacoplada): `scripts/fila_finetune.sh`, log em `artefatos/treino/fila.log`.
  - Acompanhar: `tail -f artefatos/treino/fila.log` e `tail -1 artefatos/treino/rodada_<X>/log.jsonl`.
  - Retomar depois de uma falha: `PULAR="A mineracao T1" setsid nohup bash scripts/fila_finetune.sh > ... &` (liste as etapas já concluídas).

**Código novo, sem commit** (em `src/neural/` deste worktree):

| Arquivo | Função |
|---|---|
| `pares.py` | pares de treino (review do treino → texto do jogo), dedup e filtros das consultas, até N por jogo |
| `negativos.py` | negativos difíceis minerados por um modelo, com filtros de título e de 95% da nota do positivo |
| `otimizador_cpu.py` | AdamW com estado na RAM + escala de perda fp16 |
| `finetune.py` | GradCache próprio, fp16 misto, checkpointing, avaliação na validação, salva o melhor |
| `escolher.py` | regra de decisão entre rodadas, grava `decisoes.jsonl` |
| `exportar.py` | vetores + top 100 exato no formato do contrato |

Mais `scripts/fila_finetune.sh`, `docs/notas/I02.md` e este plano.

**Artefatos** em `artefatos/treino/`: `pares_lim10.parquet` (144.258), `pares_lim50.parquet` (301.799), `rodada_A/` (`melhor/`, `melhor.json`, `log.jsonl`).

**Resultados até agora** (validação, avaliação interna, que bate com a oficial com diferença de 0,001):

| Método | Recall@100 | NDCG@10 | R@100 item novo |
|---|---:|---:|---:|
| BM25 sem reviews | 0,381 | 0,132 | 0,428 |
| BM25 com reviews (T15b, Matheus) | 0,449 | 0,166 | 0,411 |
| BGE-M3 base (I01) | 0,300 | 0,110 | 0,294 |
| **BGE-M3 ajustado, rodada A (fim, passo 563)** | **0,518** | **0,193** | **0,568** |

Atualização das 14:55: a rodada A terminou normalmente, e a fila registrou isso e iniciou a mineração.

**Atualização das 16:10:** **dois modelos ajustados** (decisão do Italo): o de metadados (rodadas T1→T3→T2→F) e o de metadados + reviews (`F_rev`, mesma receita, documento positivo sem a review da consulta; ver `I02.md`). A fila v2 agora tem o PID **113659** (16:15), roda um teste rápido de 2 passos logo após a T1 (não é fatal) e termina com a `F_rev` e as exportações `bge_ftrev_reviews` (2048 e 4096). Se a `F_rev` ficar lenta demais para o prazo, o `melhor/` dela é salvo a cada 200 passos e pode ser usado antes do fim.

**01/12, 14:10 — F2 venceu; F2_rev curta em treino (fila v6, decisão do Italo):**
- **F2 × F** (val, pareado, bootstrap 2.000; top 100 exportado): `bge_ft2` 0,629/0,290 × `bge_ft` 0,622/0,283; R@100 +0,008 [0,005; 0,011], NDCG@10 +0,007 [0,005; 0,009]. Melhor no passo 896. Muda 3 coisas juntas (época, negativos da F, ordem dos lotes). *(seções 5, 6)*
- **Reviews no texto do jogo só na busca** (modelo treinado com metadados): `bge_ft2_reviews` 0,627/0,280; contra `bge_ft2`, R@100 −0,003 [−0,006; +0,001] e NDCG@10 −0,009 [−0,012; −0,007] → falta treinar com esse formato. *(seções 5, 7)*
- **F2_rev** (`scripts/fila_finetune_v6.sh`): F2 + 1 época, 109.877 pares sem ruído (`pares_lim10f_neg3_F_rev`; negativos da F, 3,6% dos pares com algum negativo aleatório; doc positivo sem a review da consulta, 10 pares ainda contêm o texto dela), avaliação no catálogo com reviews, semente 44, lr 1e-5. Comparar com `bge_ft2_reviews` e `bge_ft2`; ressalva: uma época a mais. Limite: 02/12 às 8h.

**30/11, 17:45 — F pronta, F_rev caiu, fila v5 (decisão do Italo: opção 3):**
- **F venceu a T6** (R@100 0,621 × 0,577; NDCG@10 0,282 × 0,242; melhor no passo 2016). Exportados `bge`, `bge_reviews`, `bge_ft`, `bge_ft_reviews` e `bge_ft_reviews_4096` (só validação).
- **Validação (top 100 exportado):** `bge_ft` 0,622/0,283; `bge_ft_reviews` 0,625/0,280; `_4096` 0,624/0,280; `bge_reviews` 0,299/0,114; BM25 com reviews 0,449/0,166. Pareado (bootstrap, 1.000): `bge_ft_reviews` − `bge_ft` = R@100 +0,003 [−0,000; +0,006], NDCG@10 −0,003 [−0,006; −0,001]; `bge_ft_reviews` − BM25 com reviews = R@100 +0,176 [0,169; 0,183]. 4096 − 2048: sem diferença de R@100 (−0,0003) → recomendação da P1: 2048. *(seções 5, 7)*
- **F_rev caiu às 17:16** antes do 1º passo: o `finetune.py` tokenizava os 301.799 documentos com reviews de uma vez (0,27 GiB por mil textos, ~83 GiB extrapolado; a máquina tem 62) e o `systemd-oomd` matou o terminal do Orca inteiro, com a fila. → contagem em blocos de 2.000 (resultado idêntico em 20 mil textos, pico 5,5 → 0,7 GiB) e fila como serviço (`systemd-run --user --unit=fila-v5`), fora do terminal.
- **F_rev não será refeita por enquanto** (~31 h, fim em 02/12; as reviews na indexação empataram com a F) → limitação a declarar na seção 7.
- **Fila v5** (`scripts/fila_finetune_v5.sh`): negativos difíceis minerados pela F → **F2** = F + 1 época (semente 43, lr 1e-5, escolha não testada) → decisão F × F2 → se vencer, exporta `bge_ft2` e `bge_ft2_reviews`. Retomar após queda: o mesmo `systemd-run` do cabeçalho do script. Não fazer logout (Linger=no mata o serviço).
- A retomada do estado foi **testada na GPU** (interrompida no passo 2 e retomada: perdas iguais às do treino contínuo com diferença até 0,001, da ordem do não determinismo da GPU).

**29/11, ~15:50 — proteção contra queda de energia (fila v4):** vi que a energia está oscilando e que o treino só gravava o melhor modelo (sem otimizador, a cada 224 passos, por cima do anterior) → `finetune.py` passa a gravar o estado completo a cada 14 passos (`src/neural/estado_treino.py`, gravação atômica, 2 cópias) e a retomar sozinho com o mesmo comando; testado na CPU (retomar = treinar direto, bit a bit), **não testado na GPU** (ocupada). A fila **v4** (`scripts/fila_finetune_v4.sh`) substitui a v3: o mesmo comando retoma de onde parou. **Limite:** a F em andamento começou antes disso. Se cair, volta do backup do melhor modelo (`backup_F/`, hoje passo 448) com as médias do AdamW zeradas e rampa de 20 passos: é uma aproximação e terá de ser declarada. `scripts/injetar_estado_f.py` liga a gravação completa na F viva, mas exige `sudo` do Italo (`ptrace_scope=1`). Depois de uma queda: `setsid nohup bash scripts/fila_finetune_v4.sh >> "$T/fila.log" 2>&1 < /dev/null &` (na pasta `embedding-reviews`).

**29/11, 13:49 — F_rev com 1 época (decisão do Italo) e fila v3:** a T6 venceu (0,577/0,242 × 0,554/0,233 da T4) → F com 2 épocas, em andamento, término previsto ~17h de 30/11. A F_rev com 2 épocas levaria ~62 h (~94 s/passo no teste rápido de 2 passos, estimativa grosseira) e passaria do congelamento de 02/12 → **1 época** (~31 h, previsto madrugada de 02/12, sem folga). A fila v2 (PID 113659) foi parada e a **v3** (`scripts/fila_finetune_v3.sh`, PID em `pgrep`/`fila.log`) espera a F, decide F × T6, exporta e treina a F_rev; exportação com erro não impede mais a F_rev. **Ressalva para o relatório (seções 5 e 7):** F e F_rev têm números de épocas diferentes; a diferença entre elas mistura o efeito das reviews no documento com o do treino mais curto.

**28/11, 20:40 — placar dos testes e notebook descartado:**

| Decisão | Comparação (val, lim10) | R@100 / NDCG@10 | Vence |
|---|---|---|---|
| 1 | A (escala 20) × T1 (escala 50) | 0,518/0,193 × 0,521/0,195 | T1 (desempate) |
| 2 | T1 × T3 (sem ruído) | 0,521 × 0,517 | T1 |
| 3 | T1 × T2 (+3 negativos difíceis) | 0,521 × **0,535**/0,218 | T2 |
| 4 | T2 × T4 (lr 2e-5) | 0,535 × **0,554**/0,233 | T4 |
| 5 | T4 × T5 (lote 1.024, 140 passos) | 0,554 × 0,532/0,215 | T4 (lote 256) |
| 6 | T4 × T6 (2 épocas) | 0,554/0,233 × **0,577**/0,242 | T6 |

Vi que a T5 perdeu com a mesma lr e 4× menos passos → mantemos o lote 256 (a literatura sobe a lr junto com o lote; não testado por tempo). Tentei usar o notebook do Italo (GTX 1650 Ti, 4 GB, WSL2) para as exportações: a GPU travou uma vez (eventos de energia do Windows), deu erro de memória com lote 64 (`expandable_segments` ligado; causa não isolada) e, com lote 16 (causa da lentidão não investigada), levou 364 s para 2.000 consultas, contra 28 s para as 14.595 inteiras na 3080. Como a exportação na 3080 leva minutos (catálogo 282 s), não há ganho → **exportações ficam na fila da 3080**; o notebook fica pronto (`~/pns`, chave SSH), mas fora do plano.

**16:15 — mais testes antes dos treinos finais:** T1 (escala) → T3 (sem ruído) → T2 (negativos difíceis) → **T4 (lr 2e-5) → T5 (lote 1.024) → T6 (2 épocas)**, todos com 10 reviews por jogo e um fator por vez contra o melhor até ali. Só então a F (até 50 reviews por jogo) e a F_rev, herdando tudo o que venceu.

Matriz final (validação; teste uma vez no fim):

| | metadados | metadados + reviews |
|---|---|---|
| BM25 | `bm25` | `com_reviews_uteis/.../bm25` |
| BGE-M3 base | `bge` | `bge_reviews` |
| BGE-M3 ajustado em metadados | `bge_ft` | `bge_ft_reviews` (+ `_4096`) |
| BGE-M3 ajustado com reviews | — | `bge_ftrev_reviews` (+ `_4096`) |

**Atualização das 16:05 — fila v2 e escopo (decisões do Italo):**
- **Escopo da comparação:** BM25 × BGE-M3 base × BGE-M3 ajustado, cada um em {metadados, metadados + reviews}. **Sem híbrido** (a etapa 6 sai do I02) e, por ora, **sem reranker** (código parado em `src/neural/reranker.py` e `finetune_reranker.py`, sem uso).
- **Objetivo:** o melhor fine-tuning possível, usando a máquina inteira.
- **Fila v2** (`scripts/fila_finetune_v2.sh`, PID 112840 desde 16:10, espera a T1 de PID 94087): decisão 1 → T3 (pares sem ruído) → T2 (+3 negativos difíceis, com máscara de falso negativo) → F (lim50) → exportações `bge`, `bge_reviews`, `bge_ft`, `bge_ft_reviews`, `bge_ft_reviews_4096`. Detalhes em `I02.md`, seção "Fila v2".
- Para parar a fila, use `kill <PID>`, nunca `pkill -f` (o `pkill` acerta o próprio shell que contém o texto).

**Atualização das 15:40 (sessão nova):**
- A 1ª mineração deixou 51% dos pares com negativos aleatórios (alerta da §4 disparado). Causa: corte em 50 posições antes do filtro. Corrigido em `negativos.py` (TopK-PercPos fiel, `--janela 1000`), com teste. Fila parada às 14:55 e minerada de novo: lim50 na GPU, gravando os vetores em `artefatos/treino/vetores_A/`; lim10 derivado desses vetores (`--de-vetores`, roda também na CPU).
- Ficaram **26%** de completados. **Decidido manter:** são exatamente os pares em que o jogo certo está além da posição ~870 (reviews que não descrevem o jogo). Todo par com o positivo no top 200 tem 50 negativos válidos. Detalhes em `I02.md`.
- **T1 iniciada às 15:33** (PID da cadeia: `scripts/remineracao_lim10_e_fila.sh` → `fila_finetune.sh` com `PULAR="A mineracao"`). Previsão: ~19:25. A T2 começa em seguida, já com os negativos corrigidos.
- Etapa 6 adiantada: `src/busca/hibrido.py` + `tests/test_hibrido.py` prontos. Ensaios com o neural **base** em `I02.md` (RRF já ganha do BM25 com reviews: NDCG@10 0,166 → 0,178). Falta rodar com o `bge_ft`:
  ```bash
  $PY -m src.busca.hibrido --split val --ajustar \
      --entradas bm25_reviews=com_reviews_uteis/resultados/bm25_val.parquet bge_ft=resultados/bge_ft_val.parquet
  $PY -m src.busca.hibrido --split val --nome hibrido --c <c> --pesos 1 <peso> --entradas <as mesmas>
  ```
  (`com_reviews_uteis/resultados/bm25_val.parquet` foi gerado nesta máquina em 27/11 por `python -m src.avaliacao.com_reviews` e reproduz a T15b: 0,449 / 0,166.) Para o teste, o BM25 com reviews precisa do `bm25_test` nesse catálogo, que ainda não existe; gerar só na etapa 9.
- **Atenção ao retomar a fila:** use `bash scripts/fila_finetune.sh >> "$T/fila.log"` (com `>>`). O `fila.log` tem linhas antigas com "FALHOU" (mineração v2 de 15:31), então um `grep FALHOU` nele dá falso alarme.

## 2. Decisões já tomadas (motivos em `I02.md`)

1. Fine-tuning contrastivo (MNRL) com pares do **treino**; documento = **só metadados**; **um** modelo usado nos dois catálogos.
2. **fp16 misto** (o puro deixa 60,5% dos pesos parados); modelo **inteiro** treinável; AdamW com estado na CPU; vocabulário **não** cortado (preserva o português).
3. Treino com 2048 tokens (só 2,16% dos pares têm algum texto acima disso).
4. Lote de 256 sem jogo repetido; gradient checkpointing (6,81 GiB contra 8,07 GiB sem ele).
5. Estratégia: testes rápidos com 144 mil pares mudando um fator em relação ao melhor, e depois uma rodada final com mais dados. Regra em `escolher.py`: Recall@100 com diferença acima de 0,01; senão, NDCG@10.
6. B e C originais canceladas (fracas e lentas para o objetivo).

## 3. Decisões pendentes (quem decide)

| # | Questão | Opções | Recomendação |
|---|---|---|---|
| P1 | Limite de tokens na **indexação** (Italo + Matheus) | 2048, decidido pela dupla em 27/11 e no `tarefas.md`, ou 4096 (Italo gostou: só 0,15% truncado no catálogo com reviews, contra 4,17%) | Gerar as duas. A oficial é a que a dupla fechar; a outra vira análise de sensibilidade (seção 7) |
| P2 | Nomes dos métodos (Matheus) | O `tarefas.md` pede `resultados/{bge,bge_reviews}_{split}`, e a `/metricas` lê `bge` e `bge_reviews`. O I01 gerou `bgem3_*` | Base = `bge`, `bge_reviews`; ajustado = **linhas extras** `bge_ft`, `bge_ft_reviews` (avisar o Matheus) |
| P3 | Fine-tuning no plano oficial (Matheus) | Ele não está no `tarefas.md` | Mensagem ao Matheus (rascunho na conversa de 27/11): entra como linha extra, sem quebrar nada |
| P4 | Segundo treino com documentos **com reviews** | Só se a etapa 4 mostrar que `bge_ft_reviews` não supera `bge_ft` | Ver etapa 5 |
| P5 | Integração do código | Juntar o `src/neural/` deste worktree com o do I01 (checkout principal) | Antes do commit; os nomes de arquivo não colidem, exceto `__init__.py` |

## 4. Etapas

### Fase 1 — fila automática (já rodando)

| Etapa | O que faz | Previsão (estimada) | Saída |
|---|---|---|---|
| A | termina a rodada A | 27/11 ~14:50 | `rodada_A/melhor` |
| Mineração | 3 negativos por review com o modelo A, para lim10 e lim50 | ✅ 15:33 (refeita; ver §1) | `pares_lim{10,50}_neg3_A.parquet` + `.json` + `vetores_A/` |
| T1 | A + escala 50 (temperatura 0,02) | iniciada 15:33 → ~19:25 | `rodada_T1/` |
| Decisão 1 | escala 50 ou 20 | — | `decisoes.jsonl` |
| T2 | melhor + 3 negativos difíceis | **não medido**: ~11 h estimadas → 28/11 ~07h | `rodada_T2/` |
| Decisão 2 | usa ou não negativos difíceis | — | `decisoes.jsonl` |
| F | vencedores + até 50 reviews por jogo (1.179 passos) | 7 h sem negativos ou ~23 h com eles → 28/11 tarde ou 29/11 manhã | `rodada_F/` |
| Decisão 3 | melhor modelo | — | última linha de `fila.log` |

**Verificar ao longo da fila:**
- na 1ª linha de `rodada_T2/log.jsonl`, o `t_fwd_bwd_s` real. Se passar de ~80 s, a F com negativos não cabe até 29/11: rodar a F com `--max-negativos 1` (editar a linha da F no script e retomar com `PULAR`);
- no `.json` da mineração, `pares_completados_com_aleatorios`. Se for alto (> 20%), os filtros estão cortando demais;
- `passo_ok: false` frequente (mais de 2% dos passos) indica instabilidade do fp16.

### Fase 2 — depois da fila (GPU livre)

Todos os comandos rodam a partir do worktree, com `$PY` (§0) e `$T = artefatos/treino`. `MELHOR` = a rodada vencedora da decisão 3.

1. **Base no contrato** (P2), ~10 min por catálogo:
   ```bash
   $PY -m src.neural.exportar --modelo BAAI/bge-m3 --nome bge --max-tokens 2048
   $PY -m src.neural.exportar --modelo BAAI/bge-m3 --nome bge_reviews --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 2048
   ```
   Conferir que `bge_val` reproduz o `bgem3_val` do I01 (Recall@100 ≈ 0,2996).
2. **Ajustado nos dois catálogos:**
   ```bash
   $PY -m src.neural.exportar --modelo $T/rodada_$MELHOR/melhor --nome bge_ft --max-tokens 2048
   $PY -m src.neural.exportar --modelo $T/rodada_$MELHOR/melhor --nome bge_ft_reviews --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 2048
   ```
3. **Sensibilidade a 4096 tokens** (P1): repetir 1 e 2 para o catálogo com reviews com `--max-tokens 4096` e sufixo `_4096` no nome. Comparar na validação.
4. **Avaliação oficial na validação:** `$PY -m src.avaliacao.avaliar --split val --metodos bge bge_reviews bge_ft bge_ft_reviews` (mescla no `metricas.parquet` e alimenta a `/metricas`). Fechar o 2 × 2:

   | | sem reviews | com reviews |
   |---|---|---|
   | BM25 / TF-IDF | ✅ | ✅ T15b |
   | BGE-M3 base | etapa 1 | etapa 1 |
   | BGE-M3 ajustado | etapa 2 | etapa 2 |

   Fazer a comparação **pareada** (bootstrap nas mesmas consultas) entre `bge_ft` e `bge_ft_reviews`, por segmento (`item_novo` e `item_conhecido`).
5. **Condicional (P4):** se `bge_ft_reviews` ≤ `bge_ft` + 0,01 em Recall@100, testar uma rodada treinada com o documento **com reviews**. Precisa de um `pares` novo cujo `doc` venha de `com_reviews_uteis/catalogo.parquet`, **removendo do doc a própria review da consulta** (senão o modelo aprende a achar texto copiado). Custo de ~2× por passo (documentos de mediana 442 contra 212 tokens). Só se couber até 30/11.
6. **Busca híbrida (T07 do plano):** RRF de BM25 com reviews e o melhor neural, `score = Σ 1/(c + posição)`, com `c` ajustado na validação (partir de 60). É só CPU e costuma somar, porque os léxicos e o neural erram em casos diferentes.
7. **Reranker (extra, maior ganho esperado em NDCG@10):** `BAAI/bge-reranker-v2-m3` zero-shot reordenando o top-100 do melhor sistema. Medir o custo numa amostra de 500 consultas antes de rodar as 14.595, porque são 100 pares por consulta.
8. **Português (demo):** 10 a 20 consultas em PT escritas à mão, comparando o top-10 do `bge` e do `bge_ft`. Se o ajustado piorou, a demo usa o base.
9. **Teste, uma única vez:** para as configurações finais (base, ajustado, híbrido, reranker, se houver), `exportar --incluir-teste` e `avaliar --split test`. Registrar que o teste foi lido uma vez só.
10. **Fechamento:**
    - completar `docs/notas/I02.md` com os resultados de todas as rodadas, `decisoes.jsonl` vira a tabela "o que ajudou" (seção 6);
    - commit no branch, resolvendo P5;
    - avisar o Matheus para integrar (T06/T11) e consolidar no diário.

## 5. Calendário

| Data | Máquina (GPU) | Pessoas |
|---|---|---|
| 27/11 | fila: A → mineração → T1 → T2 | mensagem ao Matheus (P1–P3) |
| 28/11 | T2 → F | acompanhar a fila; código do híbrido (CPU) |
| 29/11 | F termina; etapas 1–4 | decisão P4 |
| 30/11 | etapa 5 (se for o caso) ou 7; etapas 6 e 8 | |
| 01/12 | etapa 9 (teste); 10 | integração com o Matheus |
| 02–03/12 | nenhuma funcionalidade nova | relatório e slides |

**Se atrasar:** cortar nesta ordem: etapa 5 → reranker (7) → sensibilidade a 4096 (3). A F pode rodar com 1 negativo em vez de 3. O mínimo indispensável: etapas 1, 2, 4, 6 e 9.

## 6. Riscos

- **Mineração não testada:** se falhar, a fila para com "MINERACAO ... FALHOU" no log. Corrigir e retomar com `PULAR="A"`.
- **Falsos negativos** nos negativos difíceis: o filtro de 95% e o filtro de título reduzem, mas não eliminam. Se a T2 piorar, a regra descarta os negativos automaticamente.
- **Viés de popularidade** com 50 reviews por jogo: olhar `R@100 item_novo` e a cobertura, não só o geral.
- **Ruído:** ±0,008 no Recall@100. Não escolher configurações por diferenças menores que ~0,01.
- **Validação usada várias vezes** para escolher: o número da validação fica levemente otimista. O teste (uma vez) é o número do relatório.

## 02/12, 01:05 — reranker em todas as 1ª etapas (fila v8, substitui a v7)

- **Vi** que a v7 reranquearia só a F2: "F2 + reranker" contra "BM25 puro" misturaria o efeito da 1ª etapa com o da 2ª. → **Decidimos** (Italo, 02/12) o desenho fatorial: cada 1ª etapa sem e com reranker. *(seções 3, 5)*
- A nota do cross-encoder depende só do par (review, jogo). A v8 pontua uma vez a **união** dos top 100 de 21 rodadas da I03 (base, BM25, F2, popularidade, híbridos H1-H8) + F2_rev, nas mesmas 2.000 consultas: 1.133.604 pares (5,7× a v7), em blocos c0-c8 (c0 = top 100 da F2). `src/neural/rerank_fatorial.py` reordena cada método e mede o NDCG@10 sem reranker, com reranker e com fusão RRF das duas posições (peso escolhido na metade A), com bootstrap pareado.
- O topo FT-F2 (treino) e o `bge_ft2_val` exportado têm 99,6% dos mesmos pares e NDCG@10 0,3044 × 0,3056 na amostra (ruído de fp16). A amostra é mais fácil que a validação inteira (F2: 0,304 × 0,290): comparar só dentro da amostra.
- Ordem: c0 nas duas variantes de texto, depois o resto só com metadados, por último com reviews. Tempo por par ainda não medido; se não couber, a variante com reviews fica só no c0.

## 02/12, 10:45 — decisões do Italo

- **D1** modelo neural principal: **F2** (a F2_rev empata no projetado para o teste e perde nos jogos novos). *(seções 3, 5)*
- **D2** reviews no texto do jogo: variação logo abaixo de cada método, com adendo (só treino, até 10 por jogo, 500 caracteres; jogos novos não têm). *(seções 2, 5, 7)*
- **D3** BM25 ajustado (peso por palavra): **variação**, não substitui o BM25 oficial. *(seção 6)*
- **D4** BM25 com todas as reviews: entra como baseline reforçado, em linha à parte. *(seção 5)*
- **D5** popularidade: linhas separadas "+ popularidade", sempre com novos e conhecidos. *(seções 5, 7)*
- **D6** reranker ajustado: na 1ª avaliação (passo 1.145, amostra de 1.000 consultas, F2 = 0,306) segue se NDCG@10 ≥ 0,29; entre 0,27 e 0,29, decide na 2ª; abaixo de 0,27, para.
- **D7** reranker no teste: só se o IC 95% do NDCG@10 contra a F2 ficar todo acima de zero na validação.
- **D9** demo com a F2 (coleção no Qdrant + consulta vetorizada pelo modelo da F2). **D10** página `/experimentos` e F2 na `/metricas`. **D11** ANN × exata com os vetores da F2.
- **D8** lista fechada do teste aprovada pelo Matheus (02/12): popularidade, TF-IDF, BM25; BM25 + 10 reviews, ajustado, ajustado + 10 reviews, + todas as reviews; BGE-M3 base e F2, sem e com reviews; o melhor híbrido sem popularidade e o H8; F2 + reranker só se passar na D7.

## 02/12, noite — E1, E2 e reranker

- **D6 aplicada:** reranker ajustado interrompido no passo ~2.415 (17:28). Amostra de 1.000 consultas: sem treino 0,159; passo 1.145 0,272; passo 2.290 0,267; F2 sozinha 0,306. A perda de treino seguia caindo (0,56 → 0,34): decorando os pares. Fica o passo 1.145. **D7:** não entra no teste. *(seções 3, 6, 7)*
- **E1** melhor híbrido sem popularidade no teste: **H7** (F2 + F2 com reviews + BM25 com todas, 0,640 / 0,302). Todos os híbridos ficam a menos de 0,01 de Recall@100 entre si (empate pela regra); decide o NDCG@10.
- **E2** jogo sem texto `B00GQFXGDG` (1º em ~31% das buscas da F2): **mantido no teste** (filtrar agora seria mudar o método depois de ver a validação; vai para a seção 7) e **escondido só na demo**, com os outros 2 jogos sem título.
- Lista final do teste (13): P0, T0, B1, B6, B4, B17, B11, N0, N1, FT-F2, N5, H7, H8.

- **Correção (02/12, noite):** a amostra de 1.000 consultas do treino do reranker está **contida** nas 2.000 da comparação fatorial (mesma semente; `rng.choice` sorteia os mesmos primeiros índices), e não "~140 em comum" como estimado antes. Os números do reranker são otimistas; a conclusão (não supera a F2 sozinho) não muda. *(seção 7)*
