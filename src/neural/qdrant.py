"""Conexão com o Qdrant e nome da coleção do catálogo.

O servidor roda no Docker (ver docs/notas/I01.md):
    docker run -d --name qdrant-neural -p 127.0.0.1:6333:6333 \
        -v qdrant_dados:/qdrant/storage qdrant/qdrant:v1.20.0
"""

from __future__ import annotations

import os

from src.neural.modelo import NOME_MODELO

URL_PADRAO = "http://localhost:6333"
COLECAO = f"{NOME_MODELO}_catalogo"


def conectar():
    from qdrant_client import QdrantClient

    return QdrantClient(url=os.environ.get("QDRANT_URL", URL_PADRAO), timeout=120)
