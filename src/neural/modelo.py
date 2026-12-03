"""Carrega o BGE-M3 e transforma textos em vetores densos.

Decisões (ver docs/notas/I01.md):
- Só o vetor denso do BGE-M3 (1024 dimensões, *pooling* pelo token CLS).
- Inferência em fp16 na GPU; os vetores são gravados em float32 (contrato do projeto).
- Vetores normalizados (norma 1): produto interno = cosseno.
- Consulta e catálogo passam pelo mesmo modelo, sem prefixo de instrução
  (o BGE-M3 não usa instrução na parte densa).
"""

from __future__ import annotations

import os
import platform
from pathlib import Path

import numpy as np

MODELO_HF = "BAAI/bge-m3"
NOME_MODELO = "bgem3"  # prefixo dos arquivos: vetores/bgem3_*, resultados/bgem3_*
DIMENSAO = 1024
MAX_TOKENS_PADRAO = 2048  # trunca 0,86% do catálogo e 0,08% das consultas
LOTE_PADRAO = 32


def carregar_modelo(max_tokens: int = MAX_TOKENS_PADRAO):
    """Devolve o ``SentenceTransformer`` do BGE-M3 em fp16 (GPU, se houver)."""
    import torch
    from sentence_transformers import SentenceTransformer

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    # fp16 só faz sentido na GPU; na CPU fica em float32.
    dtype = torch.float16 if dispositivo == "cuda" else torch.float32
    modelo = SentenceTransformer(
        MODELO_HF, device=dispositivo, model_kwargs={"torch_dtype": dtype}
    )
    modelo.max_seq_length = max_tokens
    return modelo


def vetorizar(modelo, textos: list[str], lote: int = LOTE_PADRAO) -> np.ndarray:
    """Transforma ``textos`` em matriz float32 (n x 1024) com linhas de norma 1."""
    vetores = modelo.encode(
        textos,
        batch_size=lote,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )
    # A normalização do modelo roda em fp16 e deixa normas como 1,0002.
    # Normalizar de novo em float32 faz numpy, FAISS e Qdrant darem o mesmo score.
    vetores = vetores.astype(np.float32)
    vetores /= np.linalg.norm(vetores, axis=1, keepdims=True)
    return np.ascontiguousarray(vetores)


def contar_tokens(modelo, textos: list[str]) -> np.ndarray:
    """Número de *tokens* de cada texto, já com os tokens especiais, sem truncar."""
    tok = modelo.tokenizer
    contagens = []
    for i in range(0, len(textos), 2000):
        enc = tok(textos[i : i + 2000], add_special_tokens=True, truncation=False)
        contagens.extend(len(ids) for ids in enc["input_ids"])
    return np.asarray(contagens, dtype=np.int64)


def revisao_modelo() -> str | None:
    """Commit do modelo no Hugging Face (lido do cache local)."""
    from huggingface_hub import try_to_load_from_cache

    caminho = try_to_load_from_cache(MODELO_HF, "config.json")
    if isinstance(caminho, (str, os.PathLike)):
        return Path(caminho).parent.name  # .../snapshots/<commit>/config.json
    return None


def ambiente() -> dict:
    """Hardware e versões, para registrar junto com os vetores."""
    import sentence_transformers
    import torch

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "sentence_transformers": sentence_transformers.__version__,
        "cpu": platform.processor() or platform.machine(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    return info
