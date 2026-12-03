"""Motor de busca neural para a web (T06): BGE-M3 ajustado (F2) sobre o catálogo só com metadados.

Consulta digitada -> vetor pelo MESMO modelo que vetorizou o catálogo -> jogos mais próximos.

Ordem de preferência, sem quebrar o site se algo faltar:
1. modelo disponível + Qdrant com a coleção ``{vetores}_catalogo`` -> busca no índice HNSW (como em produção);
2. modelo disponível, sem Qdrant -> busca EXATA com numpy sobre ``vetores/{vetores}_catalogo.npy`` (46 mil × 1.024,
   alguns milissegundos na CPU);
3. sem modelo (ex.: imagem sem PyTorch) -> só as consultas da validação, pelo top 100 já calculado em
   ``resultados/{vetores}_val.parquet``; texto livre devolve lista vazia.

O modelo (~2,2 GB) só é carregado na primeira busca, para não atrasar a subida do site.
Variáveis: ``NEURAL_VETORES`` (padrão ``bge_ft2``), ``NEURAL_DISPOSITIVO`` (``cpu`` ou ``cuda``; padrão ``cpu``),
``NEURAL_USAR_QDRANT`` (``0`` desliga), ``QDRANT_URL``.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.busca._comum import resolver_dir_artefatos
from src.contratos import REGISTRO, Resultado

logger = logging.getLogger(__name__)

NOME_MOTOR: str = "neural"
VETORES_PADRAO: str = "bge_ft2"
MAX_TOKENS: int = 2048

_CACHE: dict[tuple[Path, str], "BuscadorNeural"] = {}


class BuscadorNeural:
    """Busca densa: cosseno (produto interno de vetores de norma 1) entre a consulta e cada jogo."""

    nome = NOME_MOTOR

    def __init__(self, dir_artefatos: Path, vetores: str = VETORES_PADRAO, *,
                 codificador: Callable[[str], np.ndarray] | None = None, usar_qdrant: bool | None = None) -> None:
        self.dir_artefatos = Path(dir_artefatos)
        self.vetores = vetores
        pasta = self.dir_artefatos / "vetores"
        self.info: dict[str, Any] = json.loads((pasta / f"{vetores}_info.json").read_text())
        self.matriz = np.load(pasta / f"{vetores}_catalogo.npy", mmap_mode="r")
        self.asins = pd.read_parquet(pasta / f"{vetores}_catalogo_ids.parquet")["id"].astype(str).to_numpy()
        if self.matriz.shape[0] != len(self.asins):
            raise ValueError(f"{vetores}: {self.matriz.shape[0]} vetores para {len(self.asins)} ids")
        self._codificador = codificador
        self._trava = threading.Lock()
        self._usar_qdrant = (os.environ.get("NEURAL_USAR_QDRANT", "1") != "0") if usar_qdrant is None else usar_qdrant
        self._qdrant = None
        self._precalculado: dict[str, list[Resultado]] | None = None
        self.ultima_origem: str = ""          # "qdrant", "exata" ou "pre-calculado" (mostrado na demo)
        # Só na demo (decisão E2, 02/12): esconde os jogos sem título. Um deles (B00GQFXGDG) não tem texto nenhum e
        # o vetor "vazio" fica perto de tudo: aparece em 1º em ~31% das buscas da F2. A avaliação NÃO filtra.
        self.ocultos: set[str] = set()
        cat = self.dir_artefatos / "catalogo.parquet"
        if cat.exists():
            try:
                c = pd.read_parquet(cat, columns=["parent_asin", "titulo"])
                self.ocultos = set(c.loc[c["titulo"].fillna("").astype(str).str.strip() == "", "parent_asin"].astype(str))
            except (KeyError, ValueError):
                pass

    # ------------------------------------------------------------ modelo
    def _carregar_codificador(self) -> Callable[[str], np.ndarray] | None:
        with self._trava:
            if self._codificador is not None:
                return self._codificador
            try:
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError:
                logger.warning("Motor neural sem PyTorch/sentence-transformers: só consultas pré-calculadas.")
                return None
            dispositivo = os.environ.get("NEURAL_DISPOSITIVO", "cpu")
            dtype = torch.float16 if dispositivo == "cuda" else torch.float32
            modelo = SentenceTransformer(self.info["modelo"], device=dispositivo, model_kwargs={"torch_dtype": dtype})
            modelo.max_seq_length = int(self.info.get("max_tokens", MAX_TOKENS))

            def codificar(texto: str) -> np.ndarray:
                v = modelo.encode([texto], normalize_embeddings=True, convert_to_numpy=True)[0].astype(np.float32)
                return v / np.linalg.norm(v)

            self._codificador = codificar
            return codificar

    def _cliente_qdrant(self):
        if not self._usar_qdrant:
            return None
        if self._qdrant is None:
            try:
                from qdrant_client import QdrantClient

                cliente = QdrantClient(url=os.environ.get("QDRANT_URL", "http://localhost:6333"), timeout=5)
                if not cliente.collection_exists(f"{self.vetores}_catalogo"):
                    raise LookupError(f"coleção {self.vetores}_catalogo não existe")
                self._qdrant = cliente
            except Exception as exc:  # noqa: BLE001 - sem Qdrant, cai na busca exata
                logger.info("Qdrant indisponível (%s); usando busca exata.", exc)
                self._usar_qdrant = False
                return None
        return self._qdrant

    # ------------------------------------------------------------ busca
    def buscar_vetor(self, q: np.ndarray, k: int) -> list[Resultado]:
        cliente = self._cliente_qdrant()
        if cliente is not None:
            try:
                pts = cliente.query_points(f"{self.vetores}_catalogo", query=q.tolist(), limit=k, with_payload=True).points
                self.ultima_origem = "qdrant"
                return [Resultado(parent_asin=str(p.payload["parent_asin"]), posicao=i + 1, score=float(p.score))
                        for i, p in enumerate(pts)]
            except Exception as exc:  # noqa: BLE001
                logger.warning("Falha no Qdrant (%s); usando busca exata.", exc)
        s = np.asarray(self.matriz @ q, dtype=np.float64)
        k = min(k, len(s))
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.lexsort((self.asins[top], -s[top]))]          # empate: parent_asin crescente
        self.ultima_origem = "exata"
        return [Resultado(parent_asin=str(self.asins[i]), posicao=j + 1, score=float(s[i])) for j, i in enumerate(top)]

    def _resultados_precalculados(self) -> dict[str, list[Resultado]]:
        if self._precalculado is None:
            self._precalculado = {}
            arq = self.dir_artefatos / "resultados" / f"{self.vetores}_val.parquet"
            cons = self.dir_artefatos / "consultas_val.parquet"
            if arq.exists() and cons.exists():
                res = pd.read_parquet(arq).sort_values(["query_id", "posicao"])
                c = pd.read_parquet(cons, columns=["query_id", "texto"])
                texto = dict(zip(c["query_id"].astype(str), c["texto"].astype(str)))
                for qid, g in res.groupby("query_id", sort=False):
                    if qid in texto:
                        self._precalculado[str(texto[qid]).strip()] = [
                            Resultado(str(a), int(p), float(s)) for a, p, s in zip(g["parent_asin"], g["posicao"], g["score"])]
        return self._precalculado

    def _sem_ocultos(self, res: list[Resultado], k: int) -> list[Resultado]:
        res = [r for r in res if r.parent_asin not in self.ocultos][:k]
        return [Resultado(r.parent_asin, i + 1, r.score) for i, r in enumerate(res)]

    def buscar(self, consulta: str, k: int) -> list[Resultado]:
        consulta = (consulta or "").strip()
        if not consulta or k <= 0:
            return []
        codificar = self._carregar_codificador()
        if codificar is None:
            self.ultima_origem = "pre-calculado"
            return self._sem_ocultos(self._resultados_precalculados().get(consulta, []), k)
        return self._sem_ocultos(self.buscar_vetor(codificar(consulta), k + len(self.ocultos)), k)


def registrar(dir_artefatos: Path | None = None) -> None:
    """Registra o motor neural se os vetores existirem; sem eles, o site segue sem este motor."""
    pasta = resolver_dir_artefatos(dir_artefatos)
    vetores = os.environ.get("NEURAL_VETORES", VETORES_PADRAO)
    if not (pasta / "vetores" / f"{vetores}_catalogo.npy").exists():
        logger.info("Motor neural não registrado: faltam vetores/%s_catalogo.npy em %s.", vetores, pasta)
        return
    import importlib.util

    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("sentence_transformers") is None:
        logger.warning("Motor neural SEM PyTorch/sentence-transformers neste ambiente (%s): texto livre não retorna "
                       "nada, só as consultas da validação. Suba o site com a .venv que tem o PyTorch.",
                       __import__("sys").executable)
    chave = (pasta, vetores)
    if chave not in _CACHE:
        _CACHE[chave] = BuscadorNeural(pasta, vetores)
    REGISTRO.registrar(_CACHE[chave], substituir=True)
    if os.environ.get("NEURAL_PRECARREGAR", "1") == "1":
        # carrega o modelo em segundo plano na subida: a 1ª busca da demo não paga os ~10 s
        threading.Thread(target=_precarregar, args=(_CACHE[chave],), name="neural-precarga", daemon=True).start()


def _precarregar(buscador: BuscadorNeural) -> None:
    try:
        buscador._carregar_codificador()
        logger.warning("Modelo neural (%s) pré-carregado.", buscador.vetores)
    except Exception:  # noqa: BLE001 - sem modelo, a busca cai nos resultados pré-calculados
        logger.exception("Falha ao pré-carregar o modelo neural.")
