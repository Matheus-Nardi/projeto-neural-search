#!/bin/sh
# Compila as figuras TikZ e grava os PNG em docs/figuras/relatorio/
cd "$(dirname "$0")" || exit 1
tmp=$(mktemp -d)
for f in arquitetura_busca funil_catalogo divisao_temporal fluxo_avaliacao fluxo_experimento; do
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$tmp" "$f.tex" >"$tmp/$f.out" 2>&1 \
    || { echo "erro em $f"; grep -A4 '^!' "$tmp/$f.out"; continue; }
  pdftoppm -png -r 300 -singlefile "$tmp/$f.pdf" "../$f" && echo "ok $f"
done
rm -rf "$tmp"
