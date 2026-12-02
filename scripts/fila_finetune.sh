#!/usr/bin/env bash
# Fila de rodadas do fine-tuning do BGE-M3 (I02). Plano: docs/notas/I02-plano-execucao.md
#
# Etapas: espera a rodada A -> minera negativos com o modelo A -> T1 (escala 50)
#         -> decisão 1 -> T2 (+3 negativos difíceis) -> decisão 2 -> F (até 50 reviews/jogo) -> decisão 3
# Cada decisão vai para artefatos/treino/decisoes.jsonl (regra em src/neural/escolher.py).
#
# Rodar DESACOPLADO da sessão do Claude Code (sobrevive ao fim da sessão):
#   setsid nohup bash scripts/fila_finetune.sh [PID_DA_RODADA_A] > "$T/fila.log" 2>&1 < /dev/null &
# Acompanhar:  tail -f artefatos/treino/fila.log
# Parar:       pkill -f fila_finetune.sh ; pkill -f src.neural.finetune   (as rodadas já salvas ficam)
#
# Retomar do meio: PULAR="A mineracao T1" bash scripts/fila_finetune.sh   (etapas já concluídas)
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"
PY="$M/.venv/bin/python"
PID_A="${1:-}"
PULAR="${PULAR:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

pular() { [[ " $PULAR " == *" $1 "* ]]; }
melhor() { tr -d '\n ' < "$T/rodada_$1/melhor.json" | cut -c1-170; }

treinar() { # $1 = nome; demais = argumentos do finetune
  local nome=$1; shift
  if pular "$nome"; then echo "rodada $nome pulada (já feita): $(melhor "$nome")"; return; fi
  echo "rodada $nome iniciada $(date '+%d/%m %H:%M'): $*"
  "$PY" -m src.neural.finetune --saida "$T/rodada_$nome" "$@" > "$T/rodada_$nome.out" 2>&1
  if ! grep -q '"rotulo": "fim_epoca_0"' "$T/rodada_$nome.out"; then
    echo "RODADA $nome FALHOU $(date '+%d/%m %H:%M')"; grep -E 'Traceback|Error' "$T/rodada_$nome.out" | tail -3; exit 1
  fi
  echo "rodada $nome terminou $(date '+%d/%m %H:%M'): $(melhor "$nome")"
}

# 0) rodada A (iniciada antes desta fila)
if ! pular A; then
  if [ -n "$PID_A" ]; then while kill -0 "$PID_A" 2>/dev/null; do sleep 30; done; fi
  if grep -q '"rotulo": "fim_epoca_0"' "$T/rodada_A.out"; then
    echo "rodada A terminou: $(melhor A)"
  elif [ -f "$T/rodada_A/melhor.json" ]; then
    echo "AVISO: rodada A não chegou ao fim; segue com o melhor modelo salvo: $(melhor A)"
  else
    echo "RODADA A FALHOU sem modelo salvo"; exit 1
  fi
fi

# 1) negativos difíceis minerados pelo modelo A (3 por review)
if ! pular mineracao; then
  for n in 10 50; do
    "$PY" -m src.neural.negativos --pares "$T/pares_lim$n.parquet" --modelo "$T/rodada_A/melhor" \
        --n-neg 3 --sufixo A > "$T/negativos_lim$n.out" 2>&1 \
      || { echo "MINERACAO lim$n FALHOU"; tail -3 "$T/negativos_lim$n.out"; exit 1; }
    echo "mineração lim$n $(date '+%d/%m %H:%M'): $(grep '^{' "$T/negativos_lim$n.out")"
  done
fi

# 2) T1: A + escala 50
treinar T1 --pares "$T/pares_lim10.parquet" --avaliar-a-cada 141 --escala-sim 50
V1=$("$PY" -m src.neural.escolher --atual A --candidata T1 --mudanca "escala da perda 20 -> 50")
ESC=$([ "$V1" = T1 ] && echo 50 || echo 20); echo "decisão 1: vence $V1 -> escala $ESC"

# 3) T2: melhor até agora + 3 negativos difíceis do modelo A
treinar T2 --pares "$T/pares_lim10_neg3_A.parquet" --avaliar-a-cada 141 --escala-sim "$ESC"
V2=$("$PY" -m src.neural.escolher --atual "$V1" --candidata T2 --mudanca "+ 3 negativos difíceis (modelo A)")
PARES_F=$([ "$V2" = T2 ] && echo pares_lim50_neg3_A.parquet || echo pares_lim50.parquet)
echo "decisão 2: vence $V2 -> final com $PARES_F"

# 4) F: tudo o que venceu + até 50 reviews por jogo
treinar F --pares "$T/$PARES_F" --avaliar-a-cada 147 --escala-sim "$ESC"
V3=$("$PY" -m src.neural.escolher --atual "$V2" --candidata F --mudanca "mais dados: até 50 reviews por jogo")
echo "decisão 3: melhor modelo = rodada $V3 $(date '+%d/%m %H:%M')"
echo "FILA CONCLUIDA"
