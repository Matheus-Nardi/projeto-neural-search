"""Gera arquivos sintéticos pequenos para todos os esquemas do projeto.

Uso via CLI:
    python -m tests.fixtures.gerar --saida /caminho/destino
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


_GENEROS = (
    ("RPG", "open world quests, character progression, crafting and boss battles"),
    ("Racing", "high speed circuits, car tuning, drift physics and time trials"),
    ("Strategy", "base building, resource management, tactical battles and diplomacy"),
    ("Platformer", "precision jumping, secret collectibles, pixel art and speedruns"),
    ("Horror", "dark corridors, limited ammo, atmospheric sound design and puzzles"),
)

_PLATAFORMAS = ("PlayStation 4", "Nintendo Switch", "Xbox One", "PC")


def _gerar_catalogo(n_jogos: int, rng: np.random.Generator) -> pd.DataFrame:
    """Cria ``n_jogos`` itens de catálogo com casos de borda (nulos e itens novos)."""
    linhas = []
    # Deixa cerca de 20% dos jogos sem reviews no treino para exercitar cold-start (item_novo)
    n_novos = max(1, n_jogos // 5)
    n_conhecidos = n_jogos - n_novos

    for i in range(n_jogos):
        genero, descricao = _GENEROS[i % len(_GENEROS)]
        plataforma = _PLATAFORMAS[i % len(_PLATAFORMAS)]
        asin = f"B00GAME{i:03d}"
        titulo_base = f"Chronicle {genero} {i + 1}"
        titulo = f"{titulo_base} - {plataforma}"
        features = f"Genre: {genero}. Single player and cooperative modes."
        texto = f"{titulo}. {features} Experience {descricao} in {titulo_base}."

        # Exercita campos opcionais nulos em alguns itens
        imagem = None if i % 7 == 0 else f"https://example.invalid/img/{asin}.jpg"
        preco = None if i % 6 == 0 else round(float(rng.uniform(9.99, 69.99)), 2)

        if i < n_conhecidos:
            n_reviews = int(rng.integers(1, 250))
            nota_media = round(float(rng.uniform(2.8, 5.0)), 2)
        else:
            n_reviews = 0
            nota_media = None

        linhas.append(
            {
                "parent_asin": asin,
                "titulo": titulo,
                "texto": texto,
                "imagem": imagem,
                "preco": preco,
                "nota_media_treino": nota_media,
                "n_reviews_treino": n_reviews,
            }
        )

    return pd.DataFrame(linhas)


def _gerar_popularidade(catalogo: pd.DataFrame) -> pd.DataFrame:
    """Calcula o ranking de popularidade a partir das contagens de treino."""
    conhecidos = catalogo[catalogo["n_reviews_treino"] > 0].copy()
    conhecidos = conhecidos.sort_values(
        by=["n_reviews_treino", "parent_asin"],
        ascending=[False, True],
    ).reset_index(drop=True)

    return pd.DataFrame(
        {
            "parent_asin": conhecidos["parent_asin"].astype(str),
            "n_treino": conhecidos["n_reviews_treino"].astype("int64"),
            "posicao": np.arange(1, len(conhecidos) + 1, dtype="int64"),
        }
    )


def _gerar_consultas(
    catalogo: pd.DataFrame,
    split: str,
    n_consultas: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Cria ``n_consultas`` consultas válidas (>= 100 chars, nota 4 ou 5, ts do split)."""
    if split == "val":
        ts_inicio, ts_fim = config.TS_FIM_TREINO, config.TS_FIM_VAL
    elif split == "test":
        ts_inicio, ts_fim = config.TS_FIM_VAL, config.TS_FIM_TESTE
    else:
        raise ValueError(f"Split inválido: {split!r}. Use 'val' ou 'test'.")

    conhecidos = catalogo[catalogo["n_reviews_treino"] > 0].reset_index(drop=True)
    novos = catalogo[catalogo["n_reviews_treino"] == 0].reset_index(drop=True)

    linhas = []
    for i in range(n_consultas):
        # Garante mistura de itens conhecidos e novos
        eh_novo = (i % 4 == 0) and not novos.empty
        fonte = novos if eh_novo else conhecidos
        item = fonte.iloc[i % len(fonte)]

        titulo_curto = str(item["titulo"]).split(" - ")[0]
        cita_titulo = i % 5 == 0
        genero, descricao = _GENEROS[int(str(item["parent_asin"])[-3:]) % len(_GENEROS)]

        if cita_titulo:
            texto = (
                f"I spent over forty hours playing {titulo_curto} and loved every minute. "
                f"The {genero.lower()} mechanics with {descricao} kept me hooked from start to finish."
            )
        else:
            texto = (
                f"Amazing {genero.lower()} title with smooth controls and great replay value. "
                f"If you enjoy {descricao}, this release is easily worth picking up on sale."
            )

        # Garante tamanho mínimo exigido pelo contrato das consultas (>= 100 caracteres)
        assert len(texto) >= config.TAMANHO_MIN_CONSULTA

        linhas.append(
            {
                "query_id": f"{split}_{i:04d}",
                "texto": texto,
                "parent_asin": str(item["parent_asin"]),
                "nota": int(4 if i % 3 == 0 else 5),
                "timestamp": int(rng.integers(ts_inicio, ts_fim)),
                "item_novo": bool(eh_novo),
                "cita_titulo": bool(cita_titulo),
            }
        )

    return pd.DataFrame(linhas)


def _gerar_resultados(
    catalogo: pd.DataFrame,
    popularidade: pd.DataFrame,
    consultas: pd.DataFrame,
    metodo: str,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Gera ranking top-K (até 100 ou tamanho do catálogo) por consulta."""
    asins_catalogo = catalogo["parent_asin"].tolist()
    asins_pop = popularidade["parent_asin"].tolist()
    restantes = [a for a in asins_catalogo if a not in set(asins_pop)]
    ordem_pop = asins_pop + restantes

    k = min(config.TOP_K_PADRAO, len(asins_catalogo))
    linhas = []

    for row in consultas.itertuples(index=False):
        if metodo == "popularidade":
            candidatos = ordem_pop[:k]
        else:
            # Simula um buscador textual que costuma trazer o alvo nas primeiras posições
            outros = [a for a in asins_catalogo if a != row.parent_asin]
            rng.shuffle(outros)
            pos_alvo = int(rng.integers(0, min(15, k)))
            candidatos = outros[: pos_alvo] + [row.parent_asin] + outros[pos_alvo : k - 1]

        for pos, asin in enumerate(candidatos, start=1):
            linhas.append(
                {
                    "query_id": str(row.query_id),
                    "parent_asin": str(asin),
                    "posicao": int(pos),
                    "score": float(round(1.0 / (pos + 1.0), 6)),
                }
            )

    return pd.DataFrame(linhas)


def _gerar_vetores_unitarios(
    n: int, dim: int, rng: np.random.Generator
) -> np.ndarray:
    """Gera matriz ``float32`` de shape ``(n, dim)`` normalizada em norma L2."""
    mat = rng.standard_normal((n, dim)).astype(np.float32)
    normas = np.linalg.norm(mat, axis=1, keepdims=True)
    normas = np.where(normas == 0, 1.0, normas).astype(np.float32)
    return (mat / normas).astype(np.float32)


def _gerar_metricas(n_consultas: int) -> pd.DataFrame:
    """Gera tabela sintética de métricas nos K e segmentos do projeto."""
    linhas = []
    segmentos = ("todos", "item_conhecido", "item_novo", "com_titulo", "sem_titulo")
    metricas_com_ic = ("recall", "ndcg", "mrr", "novidade", "diversidade")

    for metodo, base in (("popularidade", 0.12), ("bm25", 0.42)):
        for split in ("val", "test"):
            for seg in segmentos:
                n_seg = n_consultas if seg == "todos" else max(2, n_consultas // 3)
                for k in config.KS_AVALIACAO:
                    fator_k = min(1.0, base + 0.004 * k)
                    for metrica in metricas_com_ic:
                        valor = round(float(fator_k), 4)
                        linhas.append(
                            {
                                "metodo": metodo,
                                "split": split,
                                "segmento": seg,
                                "metrica": metrica,
                                "k": int(k),
                                "valor": valor,
                                "n_consultas": int(n_seg),
                                "ic_inf": round(max(0.0, valor - 0.05), 4),
                                "ic_sup": round(min(1.0, valor + 0.05), 4),
                            }
                        )
                    # Cobertura é métrica agregada da lista (IC opcional/nulo)
                    linhas.append(
                        {
                            "metodo": metodo,
                            "split": split,
                            "segmento": seg,
                            "metrica": "cobertura",
                            "k": int(k),
                            "valor": round(min(1.0, 0.25 + 0.005 * k), 4),
                            "n_consultas": int(n_seg),
                            "ic_inf": None,
                            "ic_sup": None,
                        }
                    )

    return pd.DataFrame(linhas)


def _gerar_ann(modelo: str) -> pd.DataFrame:
    """Gera medições sintéticas de Flat, HNSW e IVF para ``ann.parquet``."""
    linhas = []
    for k in (10, 100):
        linhas.append(
            {
                "modelo": modelo,
                "indice": "Flat",
                "parametro": None,
                "valor_parametro": None,
                "k": k,
                "ann_recall": 1.0,
                "latencia_p50_ms": 1.2,
                "latencia_p95_ms": 1.8,
                "construcao_s": 0.02,
                "tamanho_mb": 0.1,
            }
        )
        for ef, rec, p50, p95 in (
            (16, 0.86, 0.15, 0.25),
            (32, 0.93, 0.22, 0.36),
            (64, 0.97, 0.35, 0.55),
            (128, 0.99, 0.60, 0.90),
        ):
            linhas.append(
                {
                    "modelo": modelo,
                    "indice": "HNSW",
                    "parametro": "efSearch",
                    "valor_parametro": float(ef),
                    "k": k,
                    "ann_recall": rec,
                    "latencia_p50_ms": p50,
                    "latencia_p95_ms": p95,
                    "construcao_s": 0.12,
                    "tamanho_mb": 0.25,
                }
            )
        for nprobe, rec, p50, p95 in (
            (1, 0.72, 0.10, 0.18),
            (4, 0.91, 0.20, 0.32),
            (8, 0.96, 0.31, 0.48),
        ):
            linhas.append(
                {
                    "modelo": modelo,
                    "indice": "IVF",
                    "parametro": "nprobe",
                    "valor_parametro": float(nprobe),
                    "k": k,
                    "ann_recall": rec,
                    "latencia_p50_ms": p50,
                    "latencia_p95_ms": p95,
                    "construcao_s": 0.08,
                    "tamanho_mb": 0.14,
                }
            )
    return pd.DataFrame(linhas)


def gerar_todos(
    destino: str | Path,
    *,
    n_jogos: int = 50,
    n_consultas: int = 20,
    dim_vetores: int = 16,
    modelo_vetores: str = "sintetico",
    seed: int = 42,
) -> dict[str, Path]:
    """Gera todos os artefatos sintéticos em ``destino`` e devolve seus caminhos."""
    raiz = Path(destino)
    dir_resultados = raiz / "resultados"
    dir_vetores = raiz / "vetores"
    dir_resultados.mkdir(parents=True, exist_ok=True)
    dir_vetores.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    caminhos: dict[str, Path] = {}

    catalogo = _gerar_catalogo(n_jogos, rng)
    popularidade = _gerar_popularidade(catalogo)
    consultas_val = _gerar_consultas(catalogo, "val", n_consultas, rng)
    consultas_test = _gerar_consultas(catalogo, "test", n_consultas, rng)

    caminhos["catalogo"] = raiz / "catalogo.parquet"
    catalogo.to_parquet(caminhos["catalogo"], index=False)

    caminhos["popularidade"] = raiz / "popularidade.parquet"
    popularidade.to_parquet(caminhos["popularidade"], index=False)

    caminhos["consultas_val"] = raiz / "consultas_val.parquet"
    consultas_val.to_parquet(caminhos["consultas_val"], index=False)

    caminhos["consultas_test"] = raiz / "consultas_test.parquet"
    consultas_test.to_parquet(caminhos["consultas_test"], index=False)

    for metodo in ("popularidade", "bm25"):
        for split, df_cons in (("val", consultas_val), ("test", consultas_test)):
            df_res = _gerar_resultados(catalogo, popularidade, df_cons, metodo, rng)
            chave = f"resultados_{metodo}_{split}"
            caminho = dir_resultados / f"{metodo}_{split}.parquet"
            df_res.to_parquet(caminho, index=False)
            caminhos[chave] = caminho

    # Vetores sintéticos (somente arrays aleatórios float32; sem modelos neurais)
    conjuntos_ids = {
        "catalogo": catalogo["parent_asin"].astype(str).tolist(),
        "val": consultas_val["query_id"].astype(str).tolist(),
        "test": consultas_test["query_id"].astype(str).tolist(),
    }
    for parte, lista_ids in conjuntos_ids.items():
        mat = _gerar_vetores_unitarios(len(lista_ids), dim_vetores, rng)
        caminho_npy = dir_vetores / f"{modelo_vetores}_{parte}.npy"
        caminho_ids = dir_vetores / f"{modelo_vetores}_{parte}_ids.parquet"
        np.save(caminho_npy, mat)
        pd.DataFrame({"id": lista_ids}).to_parquet(caminho_ids, index=False)
        caminhos[f"vetores_{parte}_npy"] = caminho_npy
        caminhos[f"vetores_{parte}_ids"] = caminho_ids

    metricas = _gerar_metricas(n_consultas)
    caminhos["metricas"] = raiz / "metricas.parquet"
    metricas.to_parquet(caminhos["metricas"], index=False)

    ann = _gerar_ann(modelo_vetores)
    caminhos["ann"] = raiz / "ann.parquet"
    ann.to_parquet(caminhos["ann"], index=False)

    return caminhos


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gera arquivos Parquet e vetores sintéticos para testes."
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path("tests/fixtures/_gerados"),
        help="Diretório de saída dos arquivos sintéticos.",
    )
    parser.add_argument("--n-jogos", type=int, default=50)
    parser.add_argument("--n-consultas", type=int, default=20)
    parser.add_argument("--dim-vetores", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    caminhos = gerar_todos(
        args.saida,
        n_jogos=args.n_jogos,
        n_consultas=args.n_consultas,
        dim_vetores=args.dim_vetores,
        seed=args.seed,
    )
    print(f"Fixtures gerados em {args.saida.resolve()} ({len(caminhos)} arquivos).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
