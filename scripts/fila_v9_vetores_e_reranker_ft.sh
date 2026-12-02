#!/usr/bin/env bash
# Fila v9 (02/12), depois da v8:
#  1) vetorização completa: a F2_rev também só com metadados (catálogo + validação + teste) e as consultas de TESTE
#     dos modelos já exportados (reaproveita o catálogo; não reescreve nada da validação).
#     O teste só é VETORIZADO e buscado (top 100 gravado); nenhuma métrica de teste é calculada aqui.
#  2) fine-tuning do reranker (versão enxuta): bge-reranker-v2-m3, 1 época nos 109.877 pares lim10f,
#     grupo de 4 (positivo + 3 negativos difíceis minerados pela F), checkpoint pelo NDCG@10 em 1.000 consultas de val.
#  3) reranker ajustado sobre a mesma união da v8 (24 métodos, 2.000 consultas) e a tabela fatorial "ft_meta".
# Rodar: systemd-run --user --unit=fila-v9 -p MemoryMax=40G -p WorkingDirectory="$PWD" bash scripts/fila_v9_vetores_e_reranker_ft.sh
# Parar: systemctl --user stop fila-v9   (o treino do reranker NÃO retoma do meio; os passos 1 e 3 pulam o que já existe)
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; V="$M/artefatos/vetores"; PY="$M/.venv/bin/python"; L="$T/fila.log"
REV=com_reviews_uteis/catalogo.parquet
exec >> "$L" 2>&1
agora() { date '+%d/%m %H:%M'; }
echo "=== fila v9 (vetores de teste + reranker ajustado) esperando a v8 $(agora)"
exec 8> "$T/fila_v8.lock"; flock 8; exec 8>&-
exec 9> "$T/fila_v9.lock"; flock -n 9 || { echo "fila v9 já está rodando"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ---------- 1) vetorização
exportar() {  # exportar <nome> <modelo> <catalogo> <modo: completo|teste>
  local nome=$1 modelo=$2 cat=$3 modo=$4
  [ -f "$V/${nome}_test.npy" ] && return 0
  local extra=(--incluir-teste); [ "$modo" = teste ] && extra=(--so-teste)
  "$PY" -m src.neural.exportar --nome "$nome" --modelo "$modelo" --catalogo "$cat" --max-tokens 2048 --lote 64 "${extra[@]}" \
      > "$T/exportar_${nome}_$modo.out" 2>&1 && echo "vetores $nome ($modo) $(agora)" \
    || { echo "VETORES $nome ($modo) FALHOU $(agora)"; tail -3 "$T/exportar_${nome}_$modo.out"; }
}
exportar bge_ft2rev          "$T/rodada_F2_rev/melhor" catalogo.parquet completo
exportar bge                 BAAI/bge-m3               catalogo.parquet teste
exportar bge_reviews         BAAI/bge-m3               $REV             teste
exportar bge_ft2             "$T/rodada_F2/melhor"     catalogo.parquet teste
exportar bge_ft2_reviews     "$T/rodada_F2/melhor"     $REV             teste
exportar bge_ft2rev_reviews  "$T/rodada_F2_rev/melhor" $REV             teste
echo "vetorização concluída $(agora): $(ls "$V" | grep -c '_test\.npy$') modelos com teste"

# ---------- 2) fine-tuning do reranker
R="$T/reranker/ft1"
ft() { "$PY" -m src.neural.finetune_reranker --pares "$T/pares_lim10f_neg3_F.parquet" --grupo 4 \
         --candidatos-val resultados/bge_ft2_val.parquet "$@"; }
if [ ! -f "$R/CONCLUIDA" ]; then
  S="$T/reranker/ft_smoke"; rm -rf "$S"
  ft --saida "$S" --max-passos 3 --amostra-val 20 > "$T/reranker_ft_smoke.out" 2>&1 \
    || { echo "RERANKER FT: TESTE CURTO FALHOU $(agora)"; tail -5 "$T/reranker_ft_smoke.out"; exit 1; }
  echo "reranker ft teste curto ok $(agora): $(grep '"passo": 3,' "$S/log.jsonl" | cut -c1-300)"
  rm -rf "$S"
  rm -rf "$R"
  echo "reranker ft1 iniciado $(agora): grupo 4, 1 época, avaliação a cada 1.145 passos"
  ft --saida "$R" --avaliar-a-cada 1145 > "$T/reranker_ft1.out" 2>&1 \
    && touch "$R/CONCLUIDA" && echo "reranker ft1 terminou $(agora): $(tr -d '\n ' < "$R/melhor.json" | cut -c1-300)" \
    || { echo "RERANKER FT1 FALHOU $(agora)"; tail -5 "$T/reranker_ft1.out"; exit 1; }
fi

# ---------- 3) reranker ajustado em todas as 1ª etapas
D="$T/reranker/fatorial"
rr() {
  local b=$1 nome="rr_ft_meta_$1"
  [ -f "$T/reranker/${nome}_val_amostra2000.json" ] && return 0
  "$PY" -m src.neural.reranker --modelo "$R/melhor" --candidatos "treino/reranker/fatorial/$b.parquet" --split val \
      --amostra 2000 --orcamento 32768 --nome "$nome" > "$T/reranker_$nome.out" 2>&1 \
    && echo "reranker $nome $(agora): $(tail -1 "$T/reranker_$nome.out" | cut -c1-400)" \
    || { echo "RERANKER $nome FALHOU $(agora)"; tail -3 "$T/reranker_$nome.out"; return 1; }
}
ok=1; for b in $(ls "$D" | grep -E '^c[0-9]+\.parquet$' | sed 's/\.parquet//' | sort -V); do rr "$b" || ok=0; done
[ $ok = 1 ] && "$PY" -m src.neural.rerank_fatorial avaliar --variante ft_meta > "$T/reranker_fatorial_ft_meta.out" 2>&1 \
  && echo "fatorial ft_meta $(agora):" && cat "$T/reranker_fatorial_ft_meta.out"
echo "FILA V9 CONCLUIDA $(agora)"
