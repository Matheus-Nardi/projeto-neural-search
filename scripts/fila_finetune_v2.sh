#!/usr/bin/env bash
# Fila v2 do fine-tuning do BGE-M3 (27/11, objetivo: melhor score). Substitui a fila v1 a partir da T1.
#   T1 (já rodando) -> decisão 1 (escala) -> T3 (pares sem ruído) -> decisão 2
#   -> T2 (+3 negativos difíceis, com máscara de falso negativo no lote) -> decisão 3
#   -> T4 (lr 2e-5) -> T5 (lote 1024) -> T6 (2 épocas), cada um contra o melhor até ali
#   -> F (lim50 com os vencedores) -> decisão 4 -> exportações finais (val) -> 4096 tokens
#   -> F_rev: 2º modelo, mesma receita, documentos COM reviews (sem a review da consulta) -> exportações
# Uso: setsid nohup bash scripts/fila_finetune_v2.sh PID_DA_T1 >> "$T/fila.log" 2>&1 < /dev/null &
# Retomar: PULAR="T1 T3 T2" bash scripts/fila_finetune_v2.sh ...  (cada decisão é refeita a partir de melhor.json)
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"
PID_T1="${1:-}"; PULAR="${PULAR:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# máquina inteira para o treino (Italo, 27/11): sem gradient checkpointing, mini-lotes de 3.072 tokens
# (benchmark de 27/11: 8,07 GiB de pico no pior lote e ~16 s/passo, contra 6,81 GiB e ~22 s com checkpointing).
# O GradCache dá o mesmo gradiente qualquer que seja a divisão em mini-lotes: muda só a velocidade.
RAPIDO="--sem-checkpointing --orc-tokens 3072"
pular() { [[ " $PULAR " == *" $1 "* ]]; }
melhor() { tr -d '\n ' < "$T/rodada_$1/melhor.json" | cut -c1-170; }
agora() { date '+%d/%m %H:%M'; }
treinar() { # $1 = nome; demais = argumentos do finetune
  local nome=$1; shift
  if pular "$nome"; then echo "rodada $nome pulada: $(melhor "$nome")"; return; fi
  echo "rodada $nome iniciada $(agora): $*"
  "$PY" -m src.neural.finetune --saida "$T/rodada_$nome" "$@" > "$T/rodada_$nome.out" 2>&1
  if ! grep -q '"rotulo": "fim_epoca_' "$T/rodada_$nome.out"; then
    echo "RODADA $nome FALHOU $(agora)"; grep -E 'Traceback|Error' "$T/rodada_$nome.out" | tail -3; exit 1
  fi
  echo "rodada $nome terminou $(agora): $(melhor "$nome")"
}
exportar() { # $1 = rótulo p/ PULAR; demais = argumentos do exportar
  local r=$1; shift
  if pular "$r"; then echo "exportação $r pulada"; return; fi
  "$PY" -m src.neural.exportar "$@" > "$T/exportar_$r.out" 2>&1 \
    && echo "exportação $r $(agora): $*" \
    || { echo "EXPORTACAO $r FALHOU $(agora)"; tail -3 "$T/exportar_$r.out"; exit 1; }
}
escolher() { "$PY" -m src.neural.escolher --atual "$1" --candidata "$2" --mudanca "$3"; }

echo "=== fila v2 iniciada $(agora)"
# 1) T1 (iniciada pela fila v1)
if ! pular T1; then
  if [ -n "$PID_T1" ]; then while kill -0 "$PID_T1" 2>/dev/null; do sleep 30; done; fi
  grep -q '"rotulo": "fim_epoca_0"' "$T/rodada_T1.out" || { echo "RODADA T1 FALHOU"; tail -3 "$T/rodada_T1.out"; exit 1; }
  echo "rodada T1 terminou $(agora): $(melhor T1)"
fi
V1=$(escolher A T1 "escala da perda 20 -> 50"); ESC=$([ "$V1" = T1 ] && echo 50 || echo 20)
echo "decisão 1: vence $V1 -> escala $ESC"

# 2) teste rápido (2 passos) das partes novas: negativos + máscara + doc com reviews + sem checkpointing.
#    Não é fatal: a T3 não usa nenhuma delas; corrigir antes da T2 se falhar.
if ! pular smoke; then
  "$PY" -m src.neural.finetune --saida "$T/rodada_smoke" --pares "$T/pares_lim10f_neg3_A_rev.parquet" \
      --catalogo com_reviews_uteis/catalogo.parquet --coluna-doc doc_rev --max-negativos 3 \
      --max-passos 2 --sem-avaliacao --escala-sim "$ESC" $RAPIDO > "$T/rodada_smoke.out" 2>&1 \
    && echo "teste rápido ok $(agora): $(grep '"passo": 2,' "$T/rodada_smoke.out" | cut -c1-220)" \
    || { echo "TESTE RAPIDO FALHOU $(agora) (segue para a T3)"; grep -E 'Error|error' "$T/rodada_smoke.out" | tail -3; }
fi

# 3) T3: pares sem ruído (filtro de consistência do E5: positivo até a posição 1000 no modelo A)
treinar T3 --pares "$T/pares_lim10f_neg3_A.parquet" --max-negativos 0 --avaliar-a-cada 107 --escala-sim "$ESC" $RAPIDO
V2=$(escolher "$V1" T3 "pares sem ruído (positivo no top 1000 do modelo A)")
if [ "$V2" = T3 ]; then P10=pares_lim10f_neg3_A.parquet; P50=pares_lim50f_neg3_A.parquet; else P10=pares_lim10_neg3_A.parquet; P50=pares_lim50_neg3_A.parquet; fi
echo "decisão 2: vence $V2 -> dados $P10 / $P50"

# 4) T2: + 3 negativos difíceis (modelo A, TopK-PercPos), máscara de falso negativo no lote
treinar T2 --pares "$T/$P10" --max-negativos 3 --avaliar-a-cada 141 --escala-sim "$ESC" $RAPIDO
V3=$(escolher "$V2" T2 "+ 3 negativos difíceis (modelo A)")
NEG=$([ "$V3" = T2 ] && echo 3 || echo 0)
echo "decisão 3: vence $V3 -> $NEG negativos difíceis"

# 4b) hiperparâmetros de otimização, um por vez, nos dados e negativos vencedores
BASE=(--pares "$T/$P10" --max-negativos "$NEG" --escala-sim "$ESC")
LR=1e-5; LOTE=256; EP=1; ATUAL=$V3
treinar T4 "${BASE[@]}" --lr 2e-5 --avaliar-a-cada 107 $RAPIDO
V=$(escolher "$ATUAL" T4 "taxa de aprendizado 1e-5 -> 2e-5"); [ "$V" = T4 ] && LR=2e-5; ATUAL=$V
echo "decisão 4: vence $V -> lr $LR"
treinar T5 "${BASE[@]}" --lr "$LR" --lote 1024 --avaliar-a-cada 27 $RAPIDO
V=$(escolher "$ATUAL" T5 "lote 256 -> 1024 (mais negativos do lote)"); [ "$V" = T5 ] && LOTE=1024; ATUAL=$V
echo "decisão 5: vence $V -> lote $LOTE"
treinar T6 "${BASE[@]}" --lr "$LR" --lote "$LOTE" --epocas 2 --avaliar-a-cada 143 $RAPIDO
V=$(escolher "$ATUAL" T6 "1 -> 2 épocas"); [ "$V" = T6 ] && EP=2; ATUAL=$V
echo "decisão 6: vence $V -> $EP época(s)"
V3=$ATUAL
OTIM=(--lr "$LR" --lote "$LOTE" --epocas "$EP")
CADA=$(( 230000 / LOTE / 4 ))

# 5) F: até 50 reviews por jogo com os vencedores
treinar F --pares "$T/$P50" --max-negativos "$NEG" --escala-sim "$ESC" "${OTIM[@]}" --avaliar-a-cada "$CADA" $RAPIDO
V4=$(escolher "$V3" F "mais dados: até 50 reviews por jogo")
echo "decisão 4: melhor modelo = rodada $V4 $(agora)"
echo "$V4" > "$T/melhor_rodada.txt"

# 6) exportações finais (só validação; o teste é rodado uma vez, no fim)
#    Matriz da comparação: {BGE-M3 base, BGE-M3 ajustado} x {metadados, metadados + reviews};
#    o BM25 nas duas colunas já existe (T02 e T15b).
MOD="$T/rodada_$V4/melhor"
exportar base     --modelo BAAI/bge-m3 --nome bge --max-tokens 2048 --lote 64
exportar base_rev --modelo BAAI/bge-m3 --nome bge_reviews --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 2048 --lote 64
exportar ft       --modelo "$MOD" --nome bge_ft --max-tokens 2048 --lote 64
exportar ft_rev   --modelo "$MOD" --nome bge_ft_reviews --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 2048 --lote 64
exportar ft_rev4k --modelo "$MOD" --nome bge_ft_reviews_4096 --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 4096 --lote 16

# 7) 2º modelo: mesma receita vencedora, documento positivo = jogo com reviews SEM a review da consulta
#    (59% dos pares do lim10 têm a própria review entre as 10 do jogo; ver I02.md)
treinar F_rev --pares "$T/${P50%.parquet}_rev.parquet" --catalogo com_reviews_uteis/catalogo.parquet \
    --coluna-doc doc_rev --max-negativos "$NEG" --escala-sim "$ESC" "${OTIM[@]}" --avaliar-a-cada "$CADA" $RAPIDO
exportar ftrev_rev   --modelo "$T/rodada_F_rev/melhor" --nome bge_ftrev_reviews --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 2048 --lote 64
exportar ftrev_rev4k --modelo "$T/rodada_F_rev/melhor" --nome bge_ftrev_reviews_4096 --catalogo com_reviews_uteis/catalogo.parquet --max-tokens 4096 --lote 16
echo "FILA V2 CONCLUIDA $(agora)"
