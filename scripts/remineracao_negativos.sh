#!/usr/bin/env bash
# Refaz a mineração com a correção do TopK-PercPos (27/11) e retoma a fila na T1.
# Codifica o lim50 uma vez e grava os vetores; o lim10 (contido no lim50) sai desses vetores.
# Com os vetores gravados, a seleção pode ser refeita na CPU (--de-vetores ... --dispositivo cpu).
set -u
W=/home/italob/orca/workspaces/projeto-neural-search/embedding-reviews
cd "$W"
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; V="$T/vetores_A"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L="$T/fila.log"
echo "--- remineração v2 (vetores gravados em vetores_A/) iniciada $(date '+%d/%m %H:%M')" >> "$L"
for n in 50 10; do
  [ -f "$T/pares_lim${n}_neg3_A.json" ] && mv -f "$T/pares_lim${n}_neg3_A.json" "$T/pares_lim${n}_neg3_A.v1.json"
  rm -f "$T/pares_lim${n}_neg3_A.parquet"
  if [ "$n" = 50 ]; then fonte=(--salvar-vetores "$V" --modelo "$T/rodada_A/melhor"); else fonte=(--de-vetores "$V"); fi
  "$PY" -m src.neural.negativos --pares "$T/pares_lim$n.parquet" "${fonte[@]}" \
      --n-neg 3 --sufixo A --janela 1000 > "$T/negativos_lim$n.out" 2>&1 \
    || { { echo "MINERACAO lim$n FALHOU"; tail -3 "$T/negativos_lim$n.out"; } >> "$L"; exit 1; }
  echo "mineração lim$n $(date '+%d/%m %H:%M'): $(grep '^{' "$T/negativos_lim$n.out")" >> "$L"
done
PULAR="A mineracao" bash scripts/fila_finetune.sh >> "$L" 2>&1
