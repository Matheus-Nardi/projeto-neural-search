#!/usr/bin/env bash
# Fila v3 (29/11): continua a v2 a partir da F, que já está rodando (não a reinicia).
# Única mudança de receita: F_rev com 1 época (decisão do Italo, 29/11: ~62 h com 2 épocas passaria do
# congelamento de 02/12). Vencedores dos testes T1-T6: escala 50, 3 negativos, lr 2e-5, lote 256; F com 2 épocas.
# Também muda: uma exportação com erro é registrada e não impede a F_rev (na v2 parava a fila).
# Uso: setsid nohup bash scripts/fila_finetune_v3.sh PID_DA_F >> "$T/fila.log" 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"
PID_F="${1:?informe o PID da F}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RAPIDO="--sem-checkpointing --orc-tokens 3072"
agora() { date '+%d/%m %H:%M'; }
melhor() { tr -d '\n ' < "$T/rodada_$1/melhor.json" | cut -c1-170; }
f_viva() { tr '\0' ' ' < "/proc/$PID_F/cmdline" 2>/dev/null | grep -q 'rodada_F '; }
exportar() {
  local r=$1; shift
  if "$PY" -m src.neural.exportar "$@" > "$T/exportar_$r.out" 2>&1; then echo "exportação $r $(agora): $*"
  else echo "EXPORTACAO $r FALHOU $(agora) (segue)"; tail -3 "$T/exportar_$r.out"; fi
}

f_viva || { echo "FILA V3: PID $PID_F não é a F"; exit 1; }
echo "=== fila v3 iniciada $(agora): espera a F (PID $PID_F); F_rev com 1 época"
while f_viva; do sleep 30; done
# exige o fim da 2ª época (o fim da 1ª também grava fim_epoca_0)
grep -q '"rotulo": "fim_epoca_1"' "$T/rodada_F.out" || { echo "RODADA F FALHOU $(agora)"; tail -3 "$T/rodada_F.out"; exit 1; }
echo "rodada F terminou $(agora): $(melhor F)"
V4=$("$PY" -m src.neural.escolher --atual T6 --candidata F --mudanca "mais dados: até 50 reviews por jogo") || exit 1
echo "decisão final: melhor modelo = rodada $V4 $(agora)"
echo "$V4" > "$T/melhor_rodada.txt"

MOD="$T/rodada_$V4/melhor"; REV=com_reviews_uteis/catalogo.parquet
exportar base     --modelo BAAI/bge-m3 --nome bge --max-tokens 2048 --lote 64
exportar base_rev --modelo BAAI/bge-m3 --nome bge_reviews --catalogo $REV --max-tokens 2048 --lote 64
exportar ft       --modelo "$MOD" --nome bge_ft --max-tokens 2048 --lote 64
exportar ft_rev   --modelo "$MOD" --nome bge_ft_reviews --catalogo $REV --max-tokens 2048 --lote 64
exportar ft_rev4k --modelo "$MOD" --nome bge_ft_reviews_4096 --catalogo $REV --max-tokens 4096 --lote 16

echo "rodada F_rev iniciada $(agora) (1 época)"
"$PY" -m src.neural.finetune --saida "$T/rodada_F_rev" --pares "$T/pares_lim50_neg3_A_rev.parquet" \
    --catalogo $REV --coluna-doc doc_rev --max-negativos 3 --escala-sim 50 --lr 2e-5 --lote 256 --epocas 1 \
    --avaliar-a-cada 224 $RAPIDO > "$T/rodada_F_rev.out" 2>&1
grep -q '"rotulo": "fim_epoca_0"' "$T/rodada_F_rev.out" || { echo "RODADA F_rev FALHOU $(agora)"; grep -E 'Traceback|Error' "$T/rodada_F_rev.out" | tail -3; exit 1; }
echo "rodada F_rev terminou $(agora): $(melhor F_rev)"
exportar ftrev_rev   --modelo "$T/rodada_F_rev/melhor" --nome bge_ftrev_reviews --catalogo $REV --max-tokens 2048 --lote 64
exportar ftrev_rev4k --modelo "$T/rodada_F_rev/melhor" --nome bge_ftrev_reviews_4096 --catalogo $REV --max-tokens 4096 --lote 16
echo "FILA V3 CONCLUIDA $(agora)"
