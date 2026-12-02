#!/usr/bin/env bash
# Fila v7 (01/12): reranker zero-shot (bge-reranker-v2-m3) sobre o top 100 da F2, DEPOIS da fila v6 (usa a GPU).
# Validação, amostra fixa de 2.000 consultas (semente 42). O texto do jogo é só metadados (RR1) ou metadados + 10 reviews (RR2).
# Rodar: systemd-run --user --unit=fila-v7 -p MemoryMax=30G -p WorkingDirectory="$PWD" bash scripts/fila_reranker_v7.sh
# Parar: systemctl --user stop fila-v7
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; L="$T/fila.log"
exec >> "$L" 2>&1
agora() { date '+%d/%m %H:%M'; }
echo "=== fila v7 (reranker) esperando a v6 $(agora)"
exec 9> "$T/fila_v6.lock"; flock 9            # a v6 (e o treino dela) segura esta trava até terminar
# se a v6 caiu sem concluir, NÃO ocupa a GPU: a F2_rev tem prioridade na retomada
[ -f "$T/rodada_F2_rev/CONCLUIDA" ] || { echo "FILA V7 CANCELADA $(agora): a F2_rev não concluiu"; exit 1; }
exec 9>&-
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rr() { "$PY" -m src.neural.reranker --candidatos resultados/bge_ft2_val.parquet --split val --amostra 2000 --orcamento 32768 "$@" \
         > "$T/reranker_$2.out" 2>&1 && echo "reranker $2 $(agora): $(tail -1 "$T/reranker_$2.out" | cut -c1-500)" \
         || { echo "RERANKER $2 FALHOU $(agora)"; tail -3 "$T/reranker_$2.out"; }; }
rr --nome rr1_zs_meta
rr --nome rr2_zs_reviews --catalogo com_reviews_uteis/catalogo.parquet
echo "FILA V7 CONCLUIDA $(agora)"
