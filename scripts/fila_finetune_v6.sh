#!/usr/bin/env bash
# Fila v6 (01/12): F2_rev = continua da F2 (1 época, versão curta) com as reviews DENTRO do texto do jogo.
# Pares: pares_lim10f_neg3_F_rev (109.877; sem ruído; negativos minerados pela F; doc positivo sem a review da consulta).
# Rodar (e retomar depois de uma queda) sempre com:
#   systemd-run --user --unit=fila-v6 -p MemoryMax=45G -p WorkingDirectory="$PWD" bash scripts/fila_finetune_v6.sh
# Parar: systemctl --user stop fila-v6
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; REV=com_reviews_uteis/catalogo.parquet; R="$T/rodada_F2_rev"
exec 9> "$T/fila_v6.lock"; flock -n 9 || { echo "fila v6 já está rodando"; exit 1; }
exec >> "$T/fila.log" 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
agora() { date '+%d/%m %H:%M'; }
echo "=== fila v6 iniciada $(agora): F2_rev = F2 + 1 época com reviews no texto do jogo"
if [ ! -f "$R/CONCLUIDA" ]; then
  "$PY" -m src.neural.finetune --saida "$R" --modelo "$T/rodada_F2/melhor" --pares "$T/pares_lim10f_neg3_F_rev.parquet" \
      --catalogo $REV --coluna-doc doc_rev --max-negativos 3 --escala-sim 50 --lr 1e-5 --lote 256 --epocas 1 --semente 44 \
      --avaliar-a-cada 107 --salvar-estado-a-cada 14 --sem-checkpointing --orc-tokens 3072 >> "$T/rodada_F2_rev.out" 2>&1
  grep -q '"rotulo": "fim_epoca_0"' "$T/rodada_F2_rev.out" || { echo "RODADA F2_rev FALHOU $(agora)"; grep -E 'Traceback|Error' "$T/rodada_F2_rev.out" | tail -3; exit 1; }
  touch "$R/CONCLUIDA"; echo "rodada F2_rev terminou $(agora): $(tr -d '\n ' < "$R/melhor.json" | cut -c1-200)"
fi
# passo 0 = nenhuma avaliação superou a F2 no catálogo com reviews: não há modelo novo a exportar
if [ "$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['passo'])" "$R/melhor.json")" = 0 ]; then
  echo "F2_rev não superou a F2 no catálogo com reviews: nada a exportar"
elif [ ! -f "$M/artefatos/vetores/bge_ft2rev_reviews_info.json" ]; then
  "$PY" -m src.neural.exportar --nome bge_ft2rev_reviews --modelo "$R/melhor" --catalogo $REV --max-tokens 2048 --lote 64 \
    > "$T/exportar_bge_ft2rev_reviews.out" 2>&1 && echo "exportação bge_ft2rev_reviews $(agora)" || echo "EXPORTACAO F2_rev FALHOU $(agora)"
fi
echo "FILA V6 CONCLUIDA $(agora)"
