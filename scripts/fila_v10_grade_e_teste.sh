#!/usr/bin/env bash
# Fila v10 (02/12): completa a grade "cada BM25 × cada modelo neural" e prepara o TESTE (sem métricas).
#  CPU (assim que a v9 exportar os vetores de teste e a F2_rev só com metadados):
#   1) I03 na validação: N10 (F2_rev só metadados) e os híbridos HX-*-N10;
#   2) reranker: pares novos da união (B17, N10, HX-*) em blocos novos, sem mexer nos já pontuados;
#   3) I03 no teste: top 100 de cada rodada com os parâmetros escolhidos na validação (nenhuma métrica).
#  GPU (depois da v9): reranker genérico (metadados e reviews) e ajustado nos blocos novos; as três tabelas fatoriais.
# Rodar: systemd-run --user --unit=fila-v10 -p MemoryMax=30G -p WorkingDirectory="$PWD" bash scripts/fila_v10_grade_e_teste.sh
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; V="$M/artefatos/vetores"; PY="$M/.venv/bin/python"; L="$T/fila.log"; LOGV="$M/artefatos/variacoes/execucao.log"
exec >> "$L" 2>&1
agora() { date '+%d/%m %H:%M'; }
echo "=== fila v10 (grade de híbridos + teste) esperando os vetores da v9 $(agora)"
exec 9> "$T/fila_v10.lock"; flock -n 9 || { echo "fila v10 já está rodando"; exit 1; }

# ---------- CPU
precisa=(bge bge_reviews bge_ft2 bge_ft2_reviews bge_ft2rev bge_ft2rev_reviews)
pronto() { for n in "${precisa[@]}"; do [ -f "$V/${n}_test.npy" ] || return 1; done; [ -f "$V/bge_ft2rev_info.json" ]; }
until pronto; do
  { systemctl --user is-active -q fila-v9 && ! grep -q "vetorização concluída" "$L"; } \
    || { echo "FILA V10: a v9 não exportou todos os vetores $(agora)"; exit 1; }
  sleep 60
done
while systemctl --user is-active -q i03-extra; do sleep 30; done
"$PY" -m src.avaliacao.variacoes --procs 8 >> "$LOGV" 2>&1 && echo "I03 val com N10 e grade HX $(agora): $(grep -c . "$M/artefatos/variacoes/rodadas.csv") linhas" \
  || { echo "FILA V10: I03 val FALHOU $(agora)"; exit 1; }
"$PY" -m src.neural.rerank_fatorial candidatos --incremental > "$T/reranker_fatorial_incremental.out" 2>&1 \
  && echo "união incremental $(agora): $(tail -1 "$T/reranker_fatorial_incremental.out" | cut -c1-500)" \
  || { echo "FILA V10: união incremental FALHOU $(agora)"; tail -3 "$T/reranker_fatorial_incremental.out"; exit 1; }
"$PY" -m src.avaliacao.variacoes --split test --procs 8 >> "$LOGV" 2>&1 \
  && echo "I03 teste (só top 100, sem métricas) $(agora): $(ls "$M/artefatos/variacoes/topos_test" | grep -c '\.npy$') rodadas" \
  || echo "FILA V10: I03 teste FALHOU $(agora)"

# ---------- GPU (depois da v9, que treina o reranker e o aplica)
echo "fila v10 esperando a v9 para a GPU $(agora)"
exec 8> "$T/fila_v9.lock"; flock 8; exec 8>&-
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
D="$T/reranker/fatorial"
rr() {  # rr <variante> <bloco> [args]
  local v=$1 b=$2; shift 2
  local nome="rr_${v}_${b}"
  [ -f "$T/reranker/${nome}_val_amostra2000.json" ] && return 0
  "$PY" -m src.neural.reranker --candidatos "treino/reranker/fatorial/$b.parquet" --split val --amostra 2000 \
      --orcamento 32768 --nome "$nome" "$@" > "$T/reranker_$nome.out" 2>&1 \
    && echo "reranker $nome $(agora): $(tail -1 "$T/reranker_$nome.out" | cut -c1-300)" \
    || { echo "RERANKER $nome FALHOU $(agora)"; tail -3 "$T/reranker_$nome.out"; }
}
blocos=$(ls "$D" | grep -E '^c[0-9]+\.parquet$' | sed 's/\.parquet//' | sort -V)
for b in $blocos; do rr meta "$b"; done
[ -f "$T/reranker/ft1/CONCLUIDA" ] && for b in $blocos; do rr ft_meta "$b" --modelo "$T/reranker/ft1/melhor"; done
for b in $blocos; do rr reviews "$b" --catalogo com_reviews_uteis/catalogo.parquet; done
for v in meta ft_meta reviews; do
  "$PY" -m src.neural.rerank_fatorial avaliar --variante $v > "$T/reranker_fatorial_$v.out" 2>&1 \
    && echo "fatorial $v $(agora):" && cat "$T/reranker_fatorial_$v.out"
done
echo "FILA V10 CONCLUIDA $(agora)"
