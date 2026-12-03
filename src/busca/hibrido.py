"""Busca híbrida por Reciprocal Rank Fusion (T07; etapa 6 do plano I02).

Cada método contribui ``peso / (c + posicao)`` para cada jogo da sua lista; o
score híbrido é a soma. Só a **posição** importa, não o score bruto, por isso o
RRF junta motores com escalas incomparáveis (BM25 sem teto x cosseno em [-1, 1])
sem normalização. ``c`` controla o quanto o topo domina: ``c`` pequeno dá peso
quase todo às primeiras posições; ``c`` grande achata a curva.

Jogos que só aparecem numa das listas recebem só aquela parcela. Desempate
determinístico por ``parent_asin`` crescente, como nos outros motores.

Uso:
    # fundir resultados já gerados (sem tocar no teste, a menos que --split test)
    python -m src.busca.hibrido --split val --nome hibrido \
        --entradas bm25_reviews=com_reviews_uteis/resultados/bm25_val.parquet \
                   bge_ft=resultados/bge_ft_val.parquet --c 60

    # ajustar c e o peso da 2ª entrada na metade A da validação, confirmar na B
    python -m src.busca.hibrido --split val --ajustar --entradas ...
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.busca._comum import resolver_dir_artefatos
from src.contratos import Buscador, Resultado, validar_dataframe, validar_parquet

NOME_MOTOR: str = "hibrido"
C_PADRAO: float = 60.0
K_SAIDA: int = 100
GRADE_C: tuple[float, ...] = (1, 5, 10, 20, 30, 45, 60, 80, 100, 150, 250)
GRADE_PESO: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


# ---------------------------------------------------------------------------
# Fusão
# ---------------------------------------------------------------------------

def tabela_posicoes(listas: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Junta as listas numa tabela (query_id, parent_asin, pos_0, pos_1, ...).

    ``pos_i`` é NaN quando o jogo não está na lista ``i``. Montada uma vez, serve
    para avaliar várias combinações de ``c`` e pesos sem refazer o *merge*.
    """
    if not listas:
        raise ValueError("RRF precisa de pelo menos uma lista.")
    tab = None
    for i, df in enumerate(listas):
        parte = df[["query_id", "parent_asin", "posicao"]].rename(columns={"posicao": f"pos_{i}"})
        parte = parte.astype({"query_id": str, "parent_asin": str})
        tab = parte if tab is None else tab.merge(parte, on=["query_id", "parent_asin"], how="outer")
    return tab.reset_index(drop=True)


def _scores(tab: pd.DataFrame, c: float, pesos: Sequence[float]) -> np.ndarray:
    total = np.zeros(len(tab), dtype=np.float64)
    for i, w in enumerate(pesos):
        pos = tab[f"pos_{i}"].to_numpy(dtype=np.float64)
        total += np.where(np.isnan(pos), 0.0, w / (c + pos))
    return total


def ranquear(tab: pd.DataFrame, c: float = C_PADRAO, pesos: Sequence[float] | None = None,
             k: int = K_SAIDA) -> pd.DataFrame:
    """Aplica o RRF numa tabela de posições e devolve o top-``k`` no contrato ``resultados``."""
    n_listas = sum(col.startswith("pos_") for col in tab.columns)
    pesos = tuple(pesos) if pesos is not None else (1.0,) * n_listas
    if len(pesos) != n_listas:
        raise ValueError(f"{len(pesos)} pesos para {n_listas} listas.")
    if c <= 0 or any(w < 0 for w in pesos):
        raise ValueError("c deve ser > 0 e os pesos >= 0.")
    out = pd.DataFrame({
        "query_id": tab["query_id"].to_numpy(),
        "parent_asin": tab["parent_asin"].to_numpy(),
        "score": _scores(tab, c, pesos),
    })
    out = out[out["score"] > 0]
    out = out.sort_values(["query_id", "score", "parent_asin"], ascending=[True, False, True],
                          kind="mergesort")
    out["posicao"] = out.groupby("query_id", sort=False).cumcount() + 1
    out = out[out["posicao"] <= k]
    return out[["query_id", "parent_asin", "posicao", "score"]].reset_index(drop=True)


def rrf(listas: Sequence[pd.DataFrame], c: float = C_PADRAO,
        pesos: Sequence[float] | None = None, k: int = K_SAIDA) -> pd.DataFrame:
    """RRF de vários arquivos ``resultados`` (todas as consultas de uma vez)."""
    return ranquear(tabela_posicoes(listas), c=c, pesos=pesos, k=k)


def fundir(listas: Sequence[Sequence[Resultado]], c: float = C_PADRAO,
           pesos: Sequence[float] | None = None, k: int = K_SAIDA) -> list[Resultado]:
    """RRF de listas de uma única consulta (uso *online*, na demo)."""
    pesos = tuple(pesos) if pesos is not None else (1.0,) * len(listas)
    if len(pesos) != len(listas):
        raise ValueError(f"{len(pesos)} pesos para {len(listas)} listas.")
    scores: dict[str, float] = {}
    for w, lista in zip(pesos, listas):
        for r in lista:
            scores[r.parent_asin] = scores.get(r.parent_asin, 0.0) + w / (c + r.posicao)
    ordem = sorted((kv for kv in scores.items() if kv[1] > 0), key=lambda kv: (-kv[1], kv[0]))
    return [Resultado(parent_asin=a, posicao=i + 1, score=s) for i, (a, s) in enumerate(ordem[:k])]


class BuscadorHibrido:
    """``Buscador`` que consulta vários motores e funde as listas com RRF."""

    def __init__(self, motores: Sequence[Buscador], *, c: float = C_PADRAO,
                 pesos: Sequence[float] | None = None, k_candidatos: int = K_SAIDA,
                 nome: str = NOME_MOTOR) -> None:
        if not motores:
            raise ValueError("BuscadorHibrido precisa de pelo menos um motor.")
        self.motores = tuple(motores)
        self.c = float(c)
        self.pesos = tuple(pesos) if pesos is not None else (1.0,) * len(self.motores)
        if len(self.pesos) != len(self.motores):
            raise ValueError("Um peso por motor.")
        self.k_candidatos = int(k_candidatos)
        self.nome = nome

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        n = max(k, self.k_candidatos)
        listas = [m.buscar(consulta, n) for m in self.motores]
        return fundir(listas, c=self.c, pesos=self.pesos, k=k)


# ---------------------------------------------------------------------------
# Ajuste na validação (metade A escolhe, metade B confirma)
# ---------------------------------------------------------------------------

def posicao_do_alvo(res: pd.DataFrame, consultas: pd.DataFrame) -> np.ndarray:
    """Posição do jogo relevante em cada consulta (inf se fora da lista), na ordem de ``consultas``."""
    acertos = consultas[["query_id", "parent_asin"]].astype(str).merge(
        res[["query_id", "parent_asin", "posicao"]].astype({"query_id": str, "parent_asin": str}),
        how="left", on=["query_id", "parent_asin"])
    return acertos["posicao"].fillna(np.inf).to_numpy(dtype=float)


def metricas_por_consulta(pos: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "recall@10": (pos <= 10).astype(float),
        "recall@100": (pos <= 100).astype(float),
        "ndcg@10": np.where(pos <= 10, 1 / np.log2(pos + 1), 0.0),
        "mrr@10": np.where(pos <= 10, 1 / pos, 0.0),
    }


def escolher(candidatos: list[dict]) -> dict:
    """Mesmo critério dos ajustes da T02: Recall@100 até 0,005 do melhor, depois NDCG@10 (metade A)."""
    melhor_r = max(c["A_recall@100"] for c in candidatos)
    aptos = [c for c in candidatos if c["A_recall@100"] >= melhor_r - 0.005]
    topo = max(c["A_ndcg@10"] for c in aptos)
    empatados = [c for c in aptos if topo - c["A_ndcg@10"] < 0.0005]
    return max(empatados, key=lambda c: c["A_recall@100"])


def diferenca_pareada(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Média de ``a - b`` e IC 95% por bootstrap sobre as consultas."""
    d = a - b
    rng = np.random.default_rng(seed)
    medias = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"media": float(d.mean()), "ic_inf": float(np.quantile(medias, 0.025)),
            "ic_sup": float(np.quantile(medias, 0.975))}


def ajustar(listas: Sequence[pd.DataFrame], nomes: Sequence[str], consultas: pd.DataFrame,
            grade_c: Sequence[float] = GRADE_C, grade_peso: Sequence[float] = GRADE_PESO,
            ) -> tuple[pd.DataFrame, dict]:
    """Grade de ``c`` x peso da última lista (as demais com peso 1), na validação.

    As consultas são ordenadas no tempo; a metade mais antiga (A) escolhe e a
    mais recente (B) só confirma, como em ``scripts/tuning_bm25.py``.
    """
    cons = consultas.sort_values(["timestamp", "query_id"], kind="mergesort").reset_index(drop=True)
    metade_a = np.arange(len(cons)) < len(cons) // 2
    tab = tabela_posicoes(listas)

    def resumo(m: dict[str, np.ndarray]) -> dict[str, float]:
        out = {}
        for nome, v in m.items():
            out[f"A_{nome}"] = float(v[metade_a].mean())
            out[f"B_{nome}"] = float(v[~metade_a].mean())
            out[f"val_{nome}"] = float(v.mean())
        return out

    individuais = {n: metricas_por_consulta(posicao_do_alvo(df, cons)) for n, df in zip(nomes, listas)}
    linhas = [{"metodo": n, "c": np.nan, "peso_ultima": np.nan, **resumo(m)} for n, m in individuais.items()]
    por_cfg: dict[tuple[float, float], dict[str, np.ndarray]] = {}
    for c in grade_c:
        for w in grade_peso:
            pesos = (1.0,) * (len(listas) - 1) + (float(w),)
            m = metricas_por_consulta(posicao_do_alvo(ranquear(tab, c=c, pesos=pesos), cons))
            por_cfg[(float(c), float(w))] = m
            linhas.append({"metodo": NOME_MOTOR, "c": float(c), "peso_ultima": float(w), **resumo(m)})

    grade = pd.DataFrame(linhas)
    cands = grade[grade["metodo"] == NOME_MOTOR].to_dict("records")
    final = escolher(cands)
    m_final = por_cfg[(final["c"], final["peso_ultima"])]
    # referência: o melhor método isolado na metade A pelo mesmo critério
    ref_nome = escolher(grade[grade["metodo"] != NOME_MOTOR].to_dict("records"))["metodo"]
    m_ref = individuais[ref_nome]
    m_c60 = por_cfg.get((60.0, 1.0))
    conf = {
        "escolhida": {"c": final["c"], "peso_ultima": final["peso_ultima"]},
        "entradas": list(nomes),
        "melhor_isolado": ref_nome,
        "B_hibrido_menos_isolado": {
            met: diferenca_pareada(m_final[met][~metade_a], m_ref[met][~metade_a])
            for met in ("recall@100", "ndcg@10")
        },
        "val": {k: v for k, v in final.items() if k.startswith("val_")},
    }
    if m_c60 is not None:
        conf["B_escolhida_menos_c60_peso1"] = {
            met: diferenca_pareada(m_final[met][~metade_a], m_c60[met][~metade_a])
            for met in ("recall@100", "ndcg@10")
        }
    return grade, conf


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _ler_entradas(pares: Sequence[str], art: Path) -> tuple[list[str], list[pd.DataFrame]]:
    nomes, listas = [], []
    for p in pares:
        if "=" not in p:
            raise SystemExit(f"Entrada {p!r} deve ser nome=caminho (relativo a artefatos/).")
        nome, caminho = p.split("=", 1)
        cam = Path(caminho)
        cam = cam if cam.is_absolute() else art / cam
        nomes.append(nome)
        listas.append(validar_parquet(cam, "resultados"))
    return nomes, listas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("val", "test"), required=True)
    ap.add_argument("--entradas", nargs="+", required=True, help="nome=caminho_resultados.parquet")
    ap.add_argument("--nome", default=NOME_MOTOR, help="nome do método na saída")
    ap.add_argument("--c", type=float, default=C_PADRAO)
    ap.add_argument("--pesos", type=float, nargs="+", default=None)
    ap.add_argument("--ajustar", action="store_true", help="grade na validação (não grava resultados)")
    ap.add_argument("--artefatos", type=Path, default=None)
    ap.add_argument("--saida-grade", type=Path, default=config.RAIZ / "docs" / "notas" / "tuning_hibrido.csv")
    a = ap.parse_args(argv)

    art = resolver_dir_artefatos(a.artefatos)
    nomes, listas = _ler_entradas(a.entradas, art)

    if a.ajustar:
        if a.split != "val":
            raise SystemExit("O ajuste só usa a validação.")
        consultas = validar_parquet(art / "consultas_val.parquet", "consultas")
        grade, conf = ajustar(listas, nomes, consultas)
        a.saida_grade.parent.mkdir(parents=True, exist_ok=True)
        grade.to_csv(a.saida_grade, index=False)
        print(json.dumps(conf, ensure_ascii=False, indent=1))
        print(f"-> {a.saida_grade}")
        return 0

    res = rrf(listas, c=a.c, pesos=a.pesos)
    validar_dataframe(res, "resultados")
    destino = art / "resultados" / f"{a.nome}_{a.split}.parquet"
    destino.parent.mkdir(parents=True, exist_ok=True)
    res.to_parquet(destino, index=False)
    print(json.dumps({"metodo": a.nome, "split": a.split, "entradas": nomes, "c": a.c,
                      "pesos": a.pesos, "linhas": len(res),
                      "consultas": int(res["query_id"].nunique())}, ensure_ascii=False))
    print(f"-> {destino}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


# ---------------------------------------------------------------------------
# Web (T07): neural (F2) + BM25 oficial com os parâmetros escolhidos na validação
# ---------------------------------------------------------------------------

# I03, rodadas H3 e HX-B1-FT-F2: c = 60 e peso 0,1 para o BM25 (na borda da grade). Com o modelo ajustado,
# o BM25 quase não acrescenta (Recall@100 0,629 → 0,629; NDCG@10 0,289 → 0,294).
C_WEB: float = 60.0
PESOS_WEB: tuple[float, float] = (1.0, 0.1)


def registrar(dir_artefatos: Path | None = None) -> None:
    """Registra o híbrido se o BM25 e o neural estiverem disponíveis; senão, o site segue sem ele."""
    from src.busca import bm25, neural
    from src.contratos import REGISTRO

    bm25.registrar(dir_artefatos)
    neural.registrar(dir_artefatos)
    if bm25.NOME_MOTOR not in REGISTRO or neural.NOME_MOTOR not in REGISTRO:
        return
    REGISTRO.registrar(BuscadorHibrido([REGISTRO.obter(neural.NOME_MOTOR), REGISTRO.obter(bm25.NOME_MOTOR)],
                                       c=C_WEB, pesos=PESOS_WEB), substituir=True)
