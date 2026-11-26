# Neural Search em Sistemas de Recomendação

Projeto A2 de Tópicos Especiais em Sistemas de Recomendação (UNITINS, 2026/2).
Estudo comparativo de busca textual de jogos (Amazon Reviews 2023, Video Games): baselines, busca neural e busca exata x ANN.

Plano, divisão de trabalho e contrato de dados: [docs/plano-projeto.md](docs/plano-projeto.md).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `src/dados/` | gera catálogo, consultas e popularidade |
| `src/busca/` | motores de busca (popularidade, BM25, neural) |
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
