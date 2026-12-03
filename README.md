# Neural Search em Sistemas de Recomendação

Projeto A2 de Tópicos Especiais em Sistemas de Recomendação (UNITINS, 2026/2).
Estudo comparativo de busca textual de jogos (Amazon Reviews 2023, Video Games): baselines, busca neural e busca exata x ANN.

Plano, divisão de trabalho e contrato de dados: [docs/plano-projeto.md](docs/plano-projeto.md).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/dados/` | gera catálogo, consultas e popularidade |
| `src/busca/` | motores de busca: popularidade, TF-IDF, BM25, neural (BGE-M3 ajustado) e híbrido |
| `src/neural/` | vetorização, fine-tuning do BGE-M3, reranker, Qdrant |
| `src/ann/` | benchmark busca exata × aproximada (ANN) |
| `src/avaliacao/` | métricas, variações (I03) e teste final |
| `src/web/` | demo (FastAPI + Jinja2 + HTMX) |
| `scripts/`, `notebooks/` | exploração dos dados |
| `docs/` | diário, plano e relatório |
| `raw/` | dados brutos (fora do Git) |
| `artefatos/` | arquivos gerados (fora do Git) |

## Ambiente

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Os dados brutos vêm de https://amazon-reviews-2023.github.io/ (categoria Video Games).
Descompacte `Video_Games.jsonl` e `meta_Video_Games.jsonl` em `raw/`.

## Como rodar

Na raiz do projeto, nesta ordem:

```bash
.venv/bin/python -m src.dados.gerar                               # arquivos base
for m in popularidade tfidf bm25; do
  .venv/bin/python -m src.busca.gerar_resultados --metodo $m --split val
done
.venv/bin/python -m src.avaliacao.avaliar --split val             # métricas
.venv/bin/python -m src.dados.suspeitos --relatorio-validacao     # itens suspeitos
.venv/bin/uvicorn src.web.main:app --reload                       # loja em http://127.0.0.1:8000
.venv/bin/python -m pytest -q                                     # testes
```

O *split* de teste foi lido **uma única vez** em 02/12 (`python -m src.avaliacao.teste_final --confirmar`), com a lista de métodos travada antes; resultados em [docs/notas/T11-teste.md](docs/notas/T11-teste.md). O script recusa uma segunda execução.

## Busca neural na demo

Precisa das dependências de `requirements-neural.txt`, dos vetores em `artefatos/vetores/` e, opcionalmente, do Qdrant:

```bash
docker run -d --name qdrant-neural -p 127.0.0.1:6333:6333 -v qdrant_dados:/qdrant/storage qdrant/qdrant:v1.20.0
.venv/bin/python -m src.neural.indexar --nome bge_ft2           # coleção do modelo ajustado (~20 s)
.venv/bin/python -m src.neural.indexar --nome bge_ft2_reviews   # versão com reviews no texto do jogo
.venv/bin/uvicorn src.web.main:app --reload
```

- O modelo ajustado (`artefatos/treino/rodada_F2/melhor`, ~2,2 GB) é carregado na primeira busca neural (~10 s na CPU).
- Sem Qdrant, a busca neural vira exata com numpy; sem PyTorch, o site sobe, mas a busca neural só responde às consultas da validação (o log avisa).
- `/experimentos` mostra o ajuste fino, as variações, os híbridos e o reranker (validação).

## Experimentos neurais

| O quê | Como | Nota |
|---|---|---|
| Fine-tuning do BGE-M3 | `src.neural.pares` → `negativos` → `finetune` → `exportar` (receitas em `scripts/fila_finetune*.sh`) | `docs/notas/I02.md` |
| Variações de todos os métodos | `python -m src.avaliacao.variacoes` | `docs/notas/I03.md` |
| Reranker | `src.neural.reranker`, `finetune_reranker`, `rerank_fatorial` | `docs/notas/I02-plano-execucao.md` |
| Exata × ANN | `python -m src.ann.benchmark --modelo bge_ft2` | gráfico em `docs/figuras/ann_recall_latencia.png` |
Guia de métricas: [docs/guia-metricas.md](docs/guia-metricas.md).
