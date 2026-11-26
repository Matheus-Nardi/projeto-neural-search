# Neural Search em Sistemas de Recomendação

Projeto A2 de Tópicos Especiais em Sistemas de Recomendação (UNITINS, 2026/2).
Estudo comparativo de busca textual de jogos (Amazon Reviews 2023, Video Games): baselines, busca neural e busca exata x ANN.

Plano, divisão de trabalho e contrato de dados: [docs/plano-projeto.md](docs/plano-projeto.md).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/dados/` | gera catálogo, consultas e popularidade |
| `src/busca/` | motores de busca (popularidade, TF-IDF, BM25; neural a fazer) |
| `src/avaliacao/` | métricas |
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

O *split* de teste fica reservado para a rodada oficial, com os parâmetros já fixados.
Guia de métricas: [docs/guia-metricas.md](docs/guia-metricas.md).
