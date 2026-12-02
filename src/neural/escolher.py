"""Compara duas rodadas de fine-tuning pela validação e registra a decisão.

Regra (o ruído do Recall@100 com 14.595 consultas é ~±0,008):
- se o Recall@100 diferir mais que ``margem`` (0,01), vence o maior;
- senão, vence o maior NDCG@10 (melhora a ordem do topo).

Imprime o nome da vencedora e acrescenta a decisão em artefatos/treino/decisoes.jsonl.

Uso:
    python -m src.neural.escolher --atual A --candidata T1 --mudanca "escala 20 -> 50"
"""

from __future__ import annotations

import argparse
import json
import time

from src import config

DIR = config.ARTEFATOS / "treino"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atual", required=True, help="melhor rodada até agora")
    ap.add_argument("--candidata", required=True)
    ap.add_argument("--mudanca", required=True, help="o que a candidata muda em relação à atual")
    ap.add_argument("--margem", type=float, default=0.01)
    a = ap.parse_args(argv)
    r = {n: json.load(open(DIR / f"rodada_{n}" / "melhor.json")) for n in (a.atual, a.candidata)}
    ra, rc = r[a.atual], r[a.candidata]
    if abs(rc["recall@100"] - ra["recall@100"]) > a.margem:
        vence = a.candidata if rc["recall@100"] > ra["recall@100"] else a.atual
        motivo = f"Recall@100 difere mais que {a.margem}"
    else:
        vence = a.candidata if rc["ndcg@10"] > ra["ndcg@10"] else a.atual
        motivo = f"Recall@100 dentro de {a.margem}: desempate por NDCG@10"
    reg = {"quando": time.strftime("%Y-%m-%d %H:%M"), "atual": a.atual, "candidata": a.candidata,
           "mudanca": a.mudanca, "vencedora": vence, "motivo": motivo,
           a.atual: {k: ra[k] for k in ("recall@100", "ndcg@10", "passo")},
           a.candidata: {k: rc[k] for k in ("recall@100", "ndcg@10", "passo")}}
    with open(DIR / "decisoes.jsonl", "a") as f:
        f.write(json.dumps(reg, ensure_ascii=False) + "\n")
    print(vence)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
