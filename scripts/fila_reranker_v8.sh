#!/usr/bin/env bash
# Fila v8 (02/12): substitui a v7. Reranker zero-shot (bge-reranker-v2-m3) em TODAS as 1ª etapas (desenho fatorial).
# Cada par (review, jogo) da união dos top 100 de 21 rodadas da I03 + F2_rev é pontuado UMA vez; depois
# src.neural.rerank_fatorial reordena cada método na CPU. Validação, as mesmas 2.000 consultas da v7 (semente 42).
# Ordem: bloco c0 (= top 100 da F2, a rodada da v7) nas duas variantes de texto; depois o resto da união,
# só metadados primeiro, com reviews por último. Retomável: blocos já pontuados (json gravado) são pulados.
# Rodar: systemd-run --user --unit=fila-v8 -p MemoryMax=30G -p WorkingDirectory="$PWD" bash scripts/fila_reranker_v8.sh
# Parar: systemctl --user stop fila-v8
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; L="$T/fila.log"; D="$T/reranker/fatorial"
exec >> "$L" 2>&1
agora() { date '+%d/%m %H:%M'; }
echo "=== fila v8 (reranker fatorial) esperando a v6 $(agora)"
exec 9> "$T/fila_v6.lock"; flock 9            # a v6 segura esta trava até terminar
[ -f "$T/rodada_F2_rev/CONCLUIDA" ] || { echo "FILA V8 CANCELADA $(agora): a F2_rev não concluiu"; exit 1; }
exec 9>&-
exec 8> "$T/fila_v8.lock"; flock -n 8 || { echo "fila v8 já está rodando"; exit 1; }

# união refeita uma vez depois da v6, para incluir a F2_rev exportada (N9)
if [ ! -f "$D/candidatos_pos_v6" ]; then
  "$PY" -m src.neural.rerank_fatorial candidatos > "$T/reranker_fatorial_candidatos.out" 2>&1 \
    && touch "$D/candidatos_pos_v6" && echo "união dos candidatos $(agora): $(tail -1 "$T/reranker_fatorial_candidatos.out" | cut -c1-400)" \
    || { echo "FILA V8: CANDIDATOS FALHARAM $(agora)"; tail -3 "$T/reranker_fatorial_candidatos.out"; exit 1; }
fi

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rr() {  # rr <variante> <bloco> [args extras]
  local v=$1 b=$2; shift 2
  local nome="rr_${v}_${b}"
  [ -f "$T/reranker/${nome}_val_amostra2000.json" ] && return 0
  "$PY" -m src.neural.reranker --candidatos "treino/reranker/fatorial/$b.parquet" --split val --amostra 2000 \
      --orcamento 32768 --nome "$nome" "$@" > "$T/reranker_$nome.out" 2>&1 \
    && echo "reranker $nome $(agora): $(tail -1 "$T/reranker_$nome.out" | cut -c1-400)" \
    || { echo "RERANKER $nome FALHOU $(agora)"; tail -3 "$T/reranker_$nome.out"; return 1; }
}
REV=(--catalogo com_reviews_uteis/catalogo.parquet)
blocos=$(ls "$D" | grep -E '^c[0-9]+\.parquet$' | sed 's/\.parquet//' | sort -V)

rr meta c0 && rr reviews c0 "${REV[@]}"
ok=1; for b in $blocos; do rr meta "$b" || ok=0; done
[ $ok = 1 ] && "$PY" -m src.neural.rerank_fatorial avaliar --variante meta > "$T/reranker_fatorial_meta.out" 2>&1 \
  && echo "fatorial meta $(agora):" && cat "$T/reranker_fatorial_meta.out"
ok=1; for b in $blocos; do rr reviews "$b" "${REV[@]}" || ok=0; done
[ $ok = 1 ] && "$PY" -m src.neural.rerank_fatorial avaliar --variante reviews > "$T/reranker_fatorial_reviews.out" 2>&1 \
  && echo "fatorial reviews $(agora):" && cat "$T/reranker_fatorial_reviews.out"
echo "FILA V8 CONCLUIDA $(agora)"
