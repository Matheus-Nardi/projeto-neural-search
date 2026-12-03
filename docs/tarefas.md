# Tarefas — desenvolvimento multiagente (Orca)

Contexto e decisões: `plano-projeto.md` (plano), `diario-exploracao.md` (achados), `relatorio/02-dados.md` (dados).

## Regras para todo agente

1. Faça **só a sua tarefa** e edite **só os arquivos listados em "Escreve"**. Se precisar mudar outro arquivo, pare e avise o coordenador.
2. Arquivos do coordenador, que os agentes não editam: `requirements.txt`, `src/config.py`, `src/contratos.py`, `docs/tarefas.md`, `docs/plano-projeto.md`, `docs/diario-exploracao.md`, `CLAUDE.md`, `.gitignore`. Exceção: a T00 cria os quatro primeiros itens de código que lhe cabem.
3. Achados vão em `docs/notas/TXX.md`, no formato **"vi X → decidimos/precisamos decidir Y"** com a seção do relatório. O coordenador consolida no diário.
4. Caminhos de dados vêm sempre de `src/config.py`. Nunca copie `raw/` nem altere seu conteúdo. O *worktree* não tem `.venv`: use o do repositório principal (`"$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python"`).
5. DuckDB com `SET memory_limit='5GB'`. Não rodar duas tarefas que leem a base completa ao mesmo tempo.
6. Não instalar pacotes fora do `requirements.txt` sem avisar.
7. **Não inventar números.** Todo valor reportado vem de um comando executado; informe o comando. Se uma contagem divergir do esperado, relate, não ajuste o código para bater.
8. Commits pequenos no branch da tarefa. Sem push e sem merge; quem integra é o coordenador.
9. Código e comentários em português, curtos e legíveis: a dupla precisa explicar tudo na apresentação.
10. Ao terminar, responda com: o que fez, comandos para verificar, resultado dos testes e o que ficou pendente.

## Quadro

Status: ⬜ a fazer · 🟦 em andamento · ✅ integrada · ⛔ bloqueada. Só o coordenador atualiza.

| ID | Tarefa | Depende de | Onda | Prazo | Quem | Status |
|---|---|---|---|---|---|---|
| T00 | Fundação: config, contratos, fixtures | — | 0 | 26/11 | agente (sozinho) | ✅ |
| T01 | Arquivos base | T00 | 1 | 27/11 | agente | ✅ |
| T02 | Popularidade, TF-IDF e BM25 | T00 (rodar: T01) | 1 | 27/11 | agente | ✅ |
| T03 | Métricas | T00 | 1 | 28/11 | agente | ✅ |
| T04 | Web: loja e busca | T00 | 1 | 27/11 | agente | ✅ |
| T05 | Benchmark exata x ANN | T00 | 1 | 28/11 | agente | ✅ |
| I01 | Entregar resultados e vetores neurais | T01 | 2 | 28/11 | Italo | ✅ |
| T06 | Importar o motor neural | I01 | 2 | 29/11 | agente | ✅ |
| T07 | Busca híbrida (RRF) | T02 (rodar: T06) | 2 | 29/11 | agente | ✅ |
| T08 | Web: comparar e métricas | T03, T04 | 2 | 29/11 | agente | 🟦 |
| T09 | Modo "sem cola" | T02, T03 | 2 | 29/11 | agente | ✅ |
| T10 | Web: controle de ANN | T04, T05 (final: T06) | 3 | 30/11 | agente | ⬜ |
| T11 | Rodada oficial de resultados | T03, T07, T09, T06 | 3 | 30/11 | agente (sozinho) | ✅ |
| T12 | Docker: web e Qdrant | T04 (neural: T06) | 3 | 30/11 | agente | ⬜ |
| T13 | Marcar itens suspeitos no catálogo | T02, T04 | 2 | 29/11 | agente | ✅ |
| T14 | Web: detalhes do jogo e explicação TF-IDF/BM25 | T02, T04 | 2 | 29/11 | agente | ✅ |
| T15 | Reviews do treino no texto do item (TF-IDF e BM25, validação) | T02, T03 | 2 | 27/11 | agente | ✅ |
| T16 | Web: aba "Comparar texto" (sem x com reviews, partes identificadas) | T14, T15 | 2 | 27/11 | agente | ✅ |
| T17 | Web: opção "com reviews" na busca | T15, T16 | 2 | 29/11 | agente | ✅ |
| D01 | Seções 1 e 7 | — | 1 | 29/11 | agente + Matheus | ⬜ |
| D02 | Fluxogramas | T00 | 2 | 01/12 | agente | ⬜ |
| D03 | Seções 2 a 6 e 8 | T11, T05 | 4 | 02/12 | agente + dupla | ⬜ |
| D04 | Slides e roteiro | D03 | 4 | 03/12 | dupla + agente | ⬜ |

Ondas: tarefas da mesma onda rodam em paralelo, cada uma em seu *worktree*. A onda 1 só começa depois da T00 integrada no `main`.

## Definições comuns

**Divisão temporal** (timestamps em ms, UTC): treino `< 1628643414042`; validação `>= 1628643414042` e `< 1658002729837`; teste `>= 1658002729837` e `< 1680307200000` (01/04/2023).

**Catálogo:** itens com `categories[-1] = 'Games'`. ID: `parent_asin`.

**Consultas:** reviews de jogos com `length(text) >= 100` e nota 4 ou 5.

**Deduplicação** *(confirmada em 26/11)*: remover só **texto repetido**. Sobre todas as reviews, manter a de menor `timestamp` (desempate: menor nota) por `(user_id, parent_asin, text)`, **antes** da divisão e dos filtros. Textos diferentes do mesmo par ficam.

**Esquemas** (em `artefatos/`):

| Arquivo | Colunas |
|---|---|
| `catalogo.parquet` | `parent_asin` str, `titulo` str, `texto` str, `imagem` str?, `preco` float?, `nota_media_treino` float?, `n_reviews_treino` int |
| `consultas_{val,test}.parquet` | `query_id` str, `texto` str, `parent_asin` str, `nota` int, `timestamp` int, `item_novo` bool, `cita_titulo` bool |
| `popularidade.parquet` | `parent_asin` str, `n_treino` int, `posicao` int |
| `resultados/{metodo}_{split}.parquet` | `query_id` str, `parent_asin` str, `posicao` int (1 a 100), `score` float |
| `vetores/{modelo}_{catalogo,val,test}.npy` + `..._ids.parquet` | matriz float32; IDs na mesma ordem das linhas |
| `metricas.parquet` | `metodo`, `split`, `segmento`, `metrica`, `k`, `valor`, `n_consultas`, `ic_inf`, `ic_sup` |
| `ann.parquet` | `modelo`, `indice`, `parametro`, `valor_parametro`, `k`, `ann_recall`, `latencia_p50_ms`, `latencia_p95_ms`, `construcao_s`, `tamanho_mb` |

`texto` do catálogo = título, *features* e descrição, nessa ordem; sem os dois últimos, só o título.
`item_novo` = item sem nenhuma review no treino. `nota_media_treino` e popularidade usam **só o treino**.

---

## Ajustes de 26/11

- Sem foco em embeddings por enquanto: só o necessário para a atividade. `torch` e `sentence-transformers` **não** são instalados; ficam em `requirements-neural.txt`.
- Workers: agentes Antigravity no Orca, com modelo e *effort* por tarefa.
- Arquivos `vetores/*_ids.parquet` têm uma única coluna, `id` (avisar o Italo).

- Textos do catálogo e das consultas sem marcas HTML (limpeza depois da deduplicação e do filtro de tamanho).
- Métricas principais, por enquanto: Recall@100 e NDCG@10.
- Cada motor em `src/busca/<nome>.py` expõe `registrar(dir_artefatos=None)`, que carrega o índice e o registra em `REGISTRO`.

## T00 — Fundação

**Objetivo:** deixar prontas as peças comuns para as demais tarefas rodarem em paralelo sem conflito.
**Escreve:** `requirements.txt`, `src/config.py`, `src/contratos.py`, `tests/`, `docs/notas/`.
**Fazer:**
- `config.py`: localizar a raiz do repositório **principal** mesmo dentro de um *worktree* (`git rev-parse --git-common-dir`), com variável de ambiente para sobrescrever; expor `RAW`, `ARTEFATOS` e as constantes de divisão temporal.
- `contratos.py`: `Resultado(parent_asin, posicao, score)`, `Protocol Buscador` com `nome` e `buscar(consulta: str, k: int)`, registro de motores por nome e os esquemas acima com uma função de validação.
- `tests/fixtures/`: script que gera parquet sintéticos pequenos (cerca de 50 jogos e 20 consultas) para todos os esquemas.
- `requirements.txt`: duckdb, pandas, pyarrow, numpy, scikit-learn, bm25s (ou rank-bm25), faiss-cpu, sentence-transformers, fastapi, uvicorn, jinja2, python-multipart, pytest, httpx, matplotlib, jupyterlab, ipykernel, ipywidgets. Instalar no `.venv` do repositório principal.
**Pronto quando:** `pytest` passa; os fixtures validam contra os esquemas; `config.RAW` resolve certo dentro de um *worktree* de teste.

## T01 — Arquivos base

**Escreve:** `src/dados/`, `tests/test_dados.py`.
**Fazer:** `python -m src.dados.gerar` cria catálogo, consultas e popularidade conforme "Definições comuns". Para `cita_titulo`, seguir o diário (título em minúsculas, sem sufixo de plataforma e sem pontuação, contido no texto); expor essa limpeza como função reutilizável. O código original dessa medição não está no repositório.
**Pronto quando:** arquivos validam nos esquemas; relatório de contagens por etapa (antes e depois da deduplicação e do corte); comparação com o diário (cerca de 46,5 mil jogos; 12.227 consultas de teste antes da deduplicação e 12.085 depois; 1,9% com título no teste completo); nenhum `(user_id, parent_asin, text)` repetido, dentro de um split ou entre splits.

## T02 — Popularidade, TF-IDF e BM25

**Escreve:** `src/busca/popularidade.py`, `src/busca/tfidf.py`, `src/busca/bm25.py`, `src/busca/gerar_resultados.py`, `tests/test_busca.py`.
**Antes:** confirmar com o coordenador se o Italo já entregou TF-IDF/BM25.
**Fazer:** três `Buscador` registrados; índice carregado uma vez; `python -m src.busca.gerar_resultados --metodo X --split val|test` grava o top 100. Popularidade devolve a mesma lista para toda consulta. Ajustar parâmetros **só na validação**.
**Pronto quando:** testes passam com fixtures; resultados de validação e teste gerados com a base real; tempo total e latência média por consulta informados.

## T03 — Métricas

**Escreve:** `src/avaliacao/`, `tests/test_metricas.py`.
**Fazer:** `python -m src.avaliacao.avaliar --split val|test` lê todos os resultados do split e grava `metricas.parquet`. K em 5, 10, 20 e 100: Recall (= HitRate, há um relevante por consulta), NDCG, MRR, cobertura do catálogo, novidade (−log2 da popularidade suavizada no treino) e diversidade intralista com vetores TF-IDF do catálogo, independentes dos modelos comparados. Segmentos: todos, item conhecido, item novo, com título, sem título. IC de 95% por *bootstrap* nas métricas por consulta.
**Pronto quando:** testes com casos calculados à mão (acerto na posição 1, na posição 3 e fora do top K) passam; consulta sem resultado conta como erro.

## T04 — Web: loja e busca

**Escreve:** `src/web/` (exceto `rotas/comparar.py`, `rotas/metricas.py`, `rotas/ann.py` e seus templates), `tests/test_web.py`.
**Fazer:** FastAPI + Jinja2 + HTMX. `/` com os populares; `/buscar?q=&metodo=` com cards (imagem, título, preço, nota, link `https://www.amazon.com/dp/{parent_asin}`) e tempo da busca. Inclusão automática de rotas em `src/web/rotas/`. Motores vêm do registro; enquanto não houver motor real, usar um falso sobre os fixtures. Visual de loja baseado em `docs/design/amazon.design.md` (cores, tipografia, cabeçalho com busca dominante, cards retos), com **nome e marca próprios**, aviso de demo acadêmica, sem logotipo, nome ou imagens de marca da Amazon. Implementar só o que a demo usa: sem carrinho, login, entrega ou rodapé de serviços; itens sem imagem ou preço não quebram o layout.
**Pronto quando:** `uvicorn src.web.main:app` sobe; testes das rotas passam; captura de tela das duas páginas.

## T05 — Benchmark exata x ANN

**Escreve:** `src/ann/`, `tests/test_ann.py`.
**Fazer:** `python -m src.ann.benchmark --modelo X` compara FAISS Flat (produto interno, vetores normalizados) com HNSW (variar `efSearch`) e IVF (variar `nprobe`): ANN Recall@10 e @100 contra o Flat, latência p50/p95 por consulta em uma *thread*, tempo de construção e tamanho. Desenvolver com vetores sintéticos ou MiniLM; trocar de modelo só mudando o argumento. Gerar gráfico recall x latência.
**Pronto quando:** teste confirma ANN Recall = 1 para o Flat contra ele mesmo; `ann.parquet` valida no esquema; máquina e versões registradas na nota. Se a busca exata já for rápida em cerca de 46 mil itens, relatar como resultado.

## I01 — Entregas do Italo

Modelo único: **BGE-M3**, só o vetor denso, normalizado, `max_seq_length = 2048`. Vetorizar as consultas e os **dois** catálogos: `artefatos/catalogo.parquet` (sem reviews) e `artefatos/com_reviews_uteis/catalogo.parquet` (com reviews; enviar por fora do Git). Busca **exata** (top 100). Entregar `vetores/` e `resultados/{bge,bge_reviews}_{split}.parquet` nos esquemas acima (com reviews, só validação); informar versão, parâmetros, hardware e tempo; enviar o código da consulta. Conferir a contagem de textos cortados com o tokenizador real.

## T06 — Importar o motor neural

**Escreve:** `src/busca/neural.py`, `src/busca/importar.py`, `tests/test_neural.py`.
**Fazer:** validar as entregas (esquemas, IDs presentes no catálogo, todas as consultas cobertas, dimensões); implementar o `Buscador` neural. Texto livre usa o modelo e o Qdrant se disponíveis; sem eles, o site continua funcionando com os resultados já calculados. Conferir se a busca exata sobre os vetores reproduz o top 10 entregue.
**Pronto quando:** relatório de validação sem pendências ou com a lista do que o Italo precisa corrigir.

## T07 — Busca híbrida

**Escreve:** `src/busca/hibrido.py`, `tests/test_hibrido.py`.
**Fazer:** Reciprocal Rank Fusion de BM25 e neural (`score = Σ 1/(c + posicao)`, `c = 60` de partida; ajustar na validação), gerando resultados e um `Buscador`.
**Pronto quando:** teste com ranking calculado à mão passa; com dados reais, gera validação e teste.

## T08 — Web: comparar e métricas

**Escreve:** `src/web/rotas/comparar.py`, `src/web/rotas/metricas.py`, templates correspondentes, `tests/test_web_comparar.py`.
**Fazer:** `/comparar/{query_id}` com os métodos em colunas, jogo correto destacado, sua posição, e botão de exemplo aleatório (usar resultados pré-calculados); `/metricas` com tabelas por segmento, IC e gráficos.
**Pronto quando:** funciona com fixtures e com um método ausente.

## T09 — Modo "sem cola"

**Escreve:** `src/avaliacao/sem_cola.py`, `tests/test_sem_cola.py`.
**Fazer:** gerar consultas com o título do jogo correto removido (mesma limpeza da T01), rodar os motores disponíveis e medir a diferença nas consultas afetadas. Para o neural, exportar o arquivo para o Italo caso o modelo não rode nesta máquina. Documentar que menções parciais ao nome continuam.
**Pronto quando:** teste de remoção passa; tabela antes x depois por método.

## T10 — Web: controle de ANN

**Escreve:** `src/web/rotas/ann.py`, template correspondente, `tests/test_web_ann.py`.
**Fazer:** `/ann` com *slider* de `efSearch` sobre os pontos **pré-calculados** de `ann.parquet`, mostrando ANN Recall, latência e o ponto destacado no gráfico. Indicar na tela que são medições anteriores, não ao vivo.
**Pronto quando:** funciona com fixtures e com o arquivo real.

## T11 — Rodada oficial de resultados

**Escreve:** `src/executar_tudo.py`, `docs/resultados.md`, `docs/figuras/`.
**Fazer:** um comando que regenera resultados, métricas e figuras; medir a latência de todos os motores na mesma máquina, separando vetorização e busca; escrever tabelas com a origem de cada número. O teste é avaliado com os parâmetros já fixados na validação.
**Pronto quando:** duas execuções dão as mesmas métricas; tabelas conferem com `metricas.parquet`.

## T12 — Docker

**Escreve:** `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `docs/docker.md`.
**Fazer:** serviços `web` (FastAPI) e `qdrant` (versão fixada, volume persistente). `raw/` e `artefatos/` entram por volume, nunca na imagem; caminhos definidos pelas variáveis de ambiente do `config.py`. Usar PyTorch só para CPU, para a imagem não ficar enorme. Geração de embeddings em GPU fica fora do Docker. Sem Qdrant ou sem modelo, o site continua funcionando com os outros motores.
**Pronto quando:** em um clone limpo, com `artefatos/` presente, `docker compose up` sobe o site; tamanho da imagem informado.

## T13 — Itens suspeitos

**Escreve:** `src/dados/suspeitos.py`, `src/dados/suspeitos_manuais.csv`, `tests/test_suspeitos.py`, `src/web/` (só o necessário para o selo, e `tests/test_web.py`), `docs/notas/T13.md`.
**Fazer:** gerar `artefatos/itens_suspeitos.parquet` (`parent_asin`, `motivo`, `origem` = `regra` ou `manual`) sem alterar catálogo, consultas ou resultados. Regra sobre `main_category` claramente de outro tipo; lista manual conferida entre os populares; selo "categoria suspeita" nos cards da loja; contar suspeitos no top 10 e top 100 de cada método na validação.
**Pronto quando:** testes passam; a precisão da regra foi conferida em amostra registrada; loja funciona sem o arquivo.

## T14 — Detalhes do jogo e explicação léxica

**Escreve:** `src/busca/tfidf.py`, `src/busca/bm25.py` (só explicação), `src/web/`, `tests/test_explicacao.py`, `tests/test_web.py`, `docs/notas/T14.md`.
**Fazer:** página `/jogo/{parent_asin}?q=` com metadados do catálogo, contribuição de cada termo no TF-IDF e no BM25 e destaque no texto; "Ver detalhes" substitui o link para a Amazon. Absorve o extra E03 na parte léxica.
**Pronto quando:** testes passam; a soma das contribuições bate com o score nos dois motores.

## D01 — Seções 1 e 7

**Escreve:** `docs/relatorio/01-caso-de-uso.md`, `docs/relatorio/07-ameacas-ab.md`.
**Fazer:** a partir do diário, caso de uso e pergunta base; ameaças (consulta = review de jogo já jogado, um relevante por consulta, título no texto, metadados de 2023, vazamento do modelo, mudança nas notas, recorte do catálogo) e proposta de teste A/B (hipótese, grupos, métrica principal e de guarda, tamanho de amostra, duração), marcada como **não executada**. Regras ABNT em `docs/abnt-rules.md`.

## D02 — Fluxogramas

**Escreve:** `docs/fluxogramas/`.
**Fazer:** arquitetura de recomendação em duas etapas e fluxo do código (Mermaid, exportado em imagem), refletindo o que **foi implementado**; marcar o que ainda é plano e revisar após a T11.

## D03 — Seções 2 a 6 e 8

**Escreve:** `docs/relatorio/`.
**Fazer:** redigir a partir de `docs/resultados.md` e das notas. Corrigir na seção 2 o classificador dos 3.776 jogos (n-gramas de caracteres, 92,8%) e os números calculados sobre o teste completo. Explicar ganhos só com evidência dos segmentos.

## D04 — Slides e roteiro

Roteiro da apresentação, demo ensaiada com consultas escolhidas e capturas de reserva caso a demo falhe.

## Extras (só se a T11 fechar até 30/11)

| ID | Tarefa |
|---|---|
| E01 | *Reranker* sobre o top 100 (máquina do Italo), com ganho e latência |
| E02 | Consultas reescritas por LLM em algumas centenas de reviews |
| E03 | "Por que este resultado?" na tela de busca |

## T15 — Reviews do treino no texto do item

**Escreve:** `src/dados/gerar_com_reviews.py`, `src/avaliacao/com_reviews.py`, `tests/test_com_reviews.py`, `docs/notas/T15.md`.
**Fazer:** variante do catálogo com até 10 reviews do **treino** mais votadas (`helpful_vote`; 100 caracteres ou mais, todas as notas, até 500 caracteres cada) após título, *features* e descrição; comparar TF-IDF e BM25 com e sem reviews na validação, com os parâmetros atuais. Saídas só em `artefatos/com_reviews_uteis/` (a primeira versão, com as 10 recentes, fica em `com_reviews/`); o catálogo principal não muda.
**Pronto quando:** testes contra vazamento passam e a nota traz a comparação pareada por segmento e o custo (índice e latência).

## T16 — Web: aba "Comparar texto"

**Escreve:** `src/dados/segmentos.py`, `src/web/`, `tests/test_segmentos.py`, `tests/test_web.py`, `docs/notas/T16.md`, `docs/figuras/web/04_comparar_texto.png`.
**Fazer:** na página do jogo, mostrar lado a lado o texto sem e com reviews, marcando de forma discreta título, *features*, descrição e reviews. As fronteiras vêm de `com_reviews_uteis/segmentos.parquet`, que deve reproduzir exatamente os dois catálogos.
**Pronto quando:** testes passam, a conferência cobre todos os jogos e a tela funciona sem o arquivo.

## Modelo de instrução para o agente

> Leia `docs/tarefas.md` (regras, definições comuns e a seção da **TXX**) e `docs/plano-projeto.md`. Execute somente a TXX, editando só os arquivos de "Escreve". Verifique o critério "Pronto quando", faça commit no seu branch, sem push e sem merge, e responda com o que fez, como verificar e o que ficou pendente.
