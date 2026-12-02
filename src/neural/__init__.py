"""Motor neural: BGE-M3 base (I01) e ajustado com reviews do treino (I02).

I01, modelo base:
1. ``python -m src.neural.vetorizar``        -> artefatos/vetores/bgem3_*.npy + _ids.parquet
2. ``python -m src.neural.indexar``          -> coleção ``bgem3_catalogo`` no Qdrant
3. ``python -m src.neural.gerar_resultados`` -> artefatos/resultados/bgem3_{val,test}.parquet

I02, fine-tuning (pares -> negativos -> finetune -> escolher -> exportar) e reranker; ver docs/notas/I02.md.
``python -m src.neural.indexar --nome bge_ft2`` carrega o modelo ajustado no Qdrant.
"""
