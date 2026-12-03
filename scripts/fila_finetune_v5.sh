#!/usr/bin/env bash
# Fila v5 (30/11): F2 = continua da F (mais 1 época) com negativos difíceis minerados pela PRÓPRIA F.
# Rodar FORA do terminal do Orca (o systemd-oomd matou a fila v4 junto com o terminal em 30/11 17:16):
#   systemd-run --user --unit=fila-v5 -p MemoryMax=45G -p WorkingDirectory="$PWD" bash scripts/fila_finetune_v5.sh
# Depois de uma queda: o mesmo comando; o que já terminou é pulado e a F2 retoma do último estado (a cada 28 passos).
# Parar: systemctl --user stop fila-v5
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; REV=com_reviews_uteis/catalogo.parquet
exec 9> "$T/fila_v5.lock"; flock -n 9 || { echo "fila v5 já está rodando"; exit 1; }
exec >> "$T/fila.log" 2>&1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
agora() { date '+%d/%m %H:%M'; }
echo "=== fila v5 iniciada $(agora): F2 = F + 1 época com negativos da F"
PARES="$T/pares_lim50_neg3_F.parquet"
if [ ! -f "${PARES%.parquet}.json" ]; then   # o .json é gravado por último
  "$PY" -m src.neural.negativos --pares "$T/pares_lim50.parquet" --modelo "$T/rodada_F/melhor" --salvar-vetores "$T/vetores_F" \
      --n-neg 3 --sufixo F --janela 1000 --semente 43 > "$T/negativos_lim50_F.out" 2>&1 \
    || { echo "MINERACAO F FALHOU $(agora)"; tail -3 "$T/negativos_lim50_F.out"; exit 1; }
  echo "mineração com a F $(agora): $(grep '^{' "$T/negativos_lim50_F.out")"
fi
if [ ! -f "$T/rodada_F2/CONCLUIDA" ]; then
  echo "rodada F2 $(agora): 1 época a partir da F, lr 1e-5 (retoma sozinha se houver estado)"
  "$PY" -m src.neural.finetune --saida "$T/rodada_F2" --modelo "$T/rodada_F/melhor" --pares "$PARES" --max-negativos 3 \
      --escala-sim 50 --lr 1e-5 --lote 256 --epocas 1 --semente 43 --avaliar-a-cada 224 --salvar-estado-a-cada 28 \
      --sem-checkpointing --orc-tokens 3072 >> "$T/rodada_F2.out" 2>&1
  grep -q '"rotulo": "fim_epoca_0"' "$T/rodada_F2.out" || { echo "RODADA F2 FALHOU $(agora)"; grep -E 'Traceback|Error' "$T/rodada_F2.out" | tail -3; exit 1; }
  touch "$T/rodada_F2/CONCLUIDA"; echo "rodada F2 terminou $(agora): $(tr -d '\n ' < "$T/rodada_F2/melhor.json" | cut -c1-200)"
fi
if [ ! -s "$T/melhor_rodada_v5.txt" ]; then
  V=$("$PY" -m src.neural.escolher --atual F --candidata F2 --mudanca "+1 época com negativos minerados pela F") || exit 1
  echo "$V" > "$T/melhor_rodada_v5.txt"; echo "decisão F x F2: vence $V $(agora)"
fi
if [ "$(cat "$T/melhor_rodada_v5.txt")" = F2 ]; then   # nomes novos: não sobrescreve bge_ft (F)
  for c in "bge_ft2|" "bge_ft2_reviews|$REV"; do
    nome=${c%%|*}; cat=${c#*|}; [ -f "$M/artefatos/vetores/${nome}_info.json" ] && continue
    "$PY" -m src.neural.exportar --nome "$nome" --modelo "$T/rodada_F2/melhor" ${cat:+--catalogo "$cat"} --max-tokens 2048 --lote 64 \
      > "$T/exportar_$nome.out" 2>&1 && echo "exportação $nome $(agora)" || echo "EXPORTACAO $nome FALHOU $(agora)"
  done
fi
echo "FILA V5 CONCLUIDA $(agora)"
