#!/usr/bin/env bash
# Continuação de remineracao_negativos.sh depois da falha do lim10 (chaves repetidas), 27/11.
set -u
cd /home/italob/orca/workspaces/projeto-neural-search/embedding-reviews
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; L="$T/fila.log"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$PY" -m src.neural.negativos --pares "$T/pares_lim10.parquet" --de-vetores "$T/vetores_A" \
    --n-neg 3 --sufixo A --janela 1000 > "$T/negativos_lim10.out" 2>&1 \
  || { { echo "MINERACAO lim10 FALHOU"; tail -3 "$T/negativos_lim10.out"; } >> "$L"; exit 1; }
echo "mineração lim10 $(date '+%d/%m %H:%M'): $(grep '^{' "$T/negativos_lim10.out")" >> "$L"
PULAR="A mineracao" bash scripts/fila_finetune.sh >> "$L" 2>&1
