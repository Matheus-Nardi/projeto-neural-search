#!/usr/bin/env bash
# Fila v4 (29/11): mesma receita da v3 (F com 2 épocas; F_rev com 1), mas RETOMÁVEL após queda de energia.
# Rodar sempre o mesmo comando, quantas vezes for preciso; o que já terminou é pulado:
#   setsid nohup bash scripts/fila_finetune_v4.sh >> "$T/fila.log" 2>&1 < /dev/null &
# - F já rodando: só espera (e copia o melhor modelo para backup_F a cada melhora).
# - F interrompida: retoma do estado completo, se houver; senão, do backup do melhor modelo (aproximação:
#   as médias do AdamW recomeçam; a F iniciada em 29/11 09:37 é anterior à gravação do estado).
# - F_rev: grava o estado a cada 14 passos e retoma sozinha.
set -u
cd "$(dirname "$0")/.."
M="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"
T="$M/artefatos/treino"; PY="$M/.venv/bin/python"; B="$T/backup_F"; REV=com_reviews_uteis/catalogo.parquet
exec 9> "$T/fila_v4.lock"; flock -n 9 || { echo "fila v4 já está rodando (ou um treino dela)"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RAPIDO="--sem-checkpointing --orc-tokens 3072"
agora() { date '+%d/%m %H:%M'; }
melhor() { tr -d '\n ' < "$T/rodada_$1/melhor.json" | cut -c1-170; }
pid_de() { local p; for p in $(pgrep -f "src.neural.finetune .*rodada_$1 "); do
             [[ "$(cat /proc/$p/comm 2>/dev/null)" == python* ]] && { echo "$p"; return; }; done; }
valor() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['passo'])" "$1"; }
backup_f() { # só quando o melhor.json é mais novo que o do backup e já assentou (a F o grava por último)
  local j="$T/rodada_F/melhor.json"
  [ -f "$j" ] && [ "$j" -nt "$B/melhor.json" ] && [ $(( $(date +%s) - $(stat -c %Y "$j") )) -gt 60 ] || return 0
  rm -rf "$B/novo"; mkdir -p "$B/novo"
  cp -a --reflink=auto "$T/rodada_F/melhor" "$j" "$B/novo/" && sync -f "$B" || return 0
  rm -rf "$B/ant"; mkdir "$B/ant"; mv "$B/melhor" "$B/melhor.json" "$B/ant/" 2>/dev/null
  mv "$B/novo/melhor" "$B/novo/melhor.json" "$B/"; sync -f "$B"
  echo "backup da F $(agora): passo $(valor "$B/melhor.json")"
}
concluir() { # $1 rodada, $2 rótulo da última época
  grep -q "\"rotulo\": \"$2\"" "$T/rodada_$1.out" || { echo "RODADA $1 FALHOU $(agora)"; grep -E 'Traceback|Error' "$T/rodada_$1.out" | tail -3; exit 1; }
  touch "$T/rodada_$1/CONCLUIDA"; echo "rodada $1 terminou $(agora): $(melhor "$1")"
}
exportar() { # pula o que já terminou (o _info.json é gravado por último); erro não impede o resto
  local r=$1 nome=$2; shift 2
  [ -f "$M/artefatos/vetores/${nome}_info.json" ] && { echo "exportação $r já feita"; return; }
  if "$PY" -m src.neural.exportar --nome "$nome" "$@" > "$T/exportar_$r.out" 2>&1; then echo "exportação $r $(agora): $nome"
  else echo "EXPORTACAO $r FALHOU $(agora) (segue)"; tail -3 "$T/exportar_$r.out"; fi
}

echo "=== fila v4 iniciada $(agora)"
if [ ! -f "$T/rodada_F/CONCLUIDA" ]; then
  P=$(pid_de F)
  if [ -n "$P" ]; then
    echo "F rodando (PID $P): espera"
    while kill -0 "$P" 2>/dev/null; do backup_f; sleep 30; done
  else
    EXTRA=()
    if ! ls "$T"/rodada_F/estado/estado*.pt >/dev/null 2>&1; then
      [ -f "$B/melhor.json" ] || { echo "FILA V4: sem backup da F"; exit 1; }
      N=$(valor "$B/melhor.json"); EXTRA=(--modelo "$B/melhor" --passo-inicial "$N")
      echo "F interrompida: retoma do backup no passo $N $(agora)"
    else echo "F interrompida: retoma do estado completo $(agora)"; fi
    "$PY" -m src.neural.finetune --saida "$T/rodada_F" --pares "$T/pares_lim50_neg3_A.parquet" --max-negativos 3 \
        --escala-sim 50 --lr 2e-5 --lote 256 --epocas 2 --avaliar-a-cada 224 $RAPIDO "${EXTRA[@]}" >> "$T/rodada_F.out" 2>&1
  fi
  concluir F fim_epoca_1
fi
if [ ! -s "$T/melhor_rodada.txt" ]; then
  V4=$("$PY" -m src.neural.escolher --atual T6 --candidata F --mudanca "mais dados: até 50 reviews por jogo") || exit 1
  echo "$V4" > "$T/melhor_rodada.txt"; echo "decisão final: melhor modelo = rodada $V4 $(agora)"
fi
MOD="$T/rodada_$(cat "$T/melhor_rodada.txt")/melhor"
exportar base     bge                 --modelo BAAI/bge-m3 --max-tokens 2048 --lote 64
exportar base_rev bge_reviews         --modelo BAAI/bge-m3 --catalogo $REV --max-tokens 2048 --lote 64
exportar ft       bge_ft              --modelo "$MOD" --max-tokens 2048 --lote 64
exportar ft_rev   bge_ft_reviews      --modelo "$MOD" --catalogo $REV --max-tokens 2048 --lote 64
exportar ft_rev4k bge_ft_reviews_4096 --modelo "$MOD" --catalogo $REV --max-tokens 4096 --lote 16
if [ ! -f "$T/rodada_F_rev/CONCLUIDA" ]; then
  echo "rodada F_rev $(agora): 1 época (retoma sozinha se houver estado)"
  P=$(pid_de F_rev); [ -n "$P" ] && { echo "F_rev já rodando (PID $P)"; exit 1; }
  "$PY" -m src.neural.finetune --saida "$T/rodada_F_rev" --pares "$T/pares_lim50_neg3_A_rev.parquet" --catalogo $REV \
      --coluna-doc doc_rev --max-negativos 3 --escala-sim 50 --lr 2e-5 --lote 256 --epocas 1 --avaliar-a-cada 224 \
      $RAPIDO >> "$T/rodada_F_rev.out" 2>&1
  concluir F_rev fim_epoca_0
fi
exportar ftrev_rev   bge_ftrev_reviews      --modelo "$T/rodada_F_rev/melhor" --catalogo $REV --max-tokens 2048 --lote 64
exportar ftrev_rev4k bge_ftrev_reviews_4096 --modelo "$T/rodada_F_rev/melhor" --catalogo $REV --max-tokens 4096 --lote 16
echo "FILA V4 CONCLUIDA $(agora)"
