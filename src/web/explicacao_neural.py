"""Explicação visual da busca neural na página do jogo.

O cosseno entre dois vetores densos não se divide por palavra como o BM25. Aqui se mostram três medidas
reais, feitas com o mesmo modelo da busca:

1. vizinhança: os jogos mais próximos da consulta, com o cosseno de cada um;
2. oclusão: quanto o cosseno com este jogo cai quando uma palavra sai da consulta (aproximação: as quedas
   não somam o score);
3. trechos: cosseno entre a consulta e cada trecho do texto do jogo, vetorizado em separado (o ranking usa
   um vetor único do texto inteiro).
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

TOP = 100
N_VIZINHOS = 8
MAX_PARTES = 24       # consulta longa: agrupa palavras vizinhas para não rodar o modelo centenas de vezes
MAX_TRECHOS = 16
N_DESTAQUES = 3
MIN_TRECHO, MAX_TRECHO = 50, 260
# mapa (unidades do viewBox)
LARGURA, ALTURA = 900, 520
RAIO_MIN, RAIO_MAX = 0.48, 1.0


def dividir_consulta(consulta: str, max_partes: int = MAX_PARTES) -> list[str]:
    """Palavras da consulta; se forem muitas, grupos de palavras vizinhas."""
    palavras = consulta.split()
    tam = max(1, math.ceil(len(palavras) / max_partes))
    return [" ".join(palavras[i:i + tam]) for i in range(0, len(palavras), tam)]


def dividir_texto(texto: str) -> list[str]:
    """Frases do texto do jogo; junta as curtas e corta as longas entre palavras."""
    trechos: list[str] = []
    atual = ""
    for frase in re.split(r"(?<=[.!?])\s+|\n+", texto or ""):
        for palavra in frase.split():
            if atual and len(atual) + len(palavra) + 1 > MAX_TRECHO:
                trechos.append(atual)
                atual = ""
            atual = f"{atual} {palavra}".strip()
        if len(atual) >= MIN_TRECHO:
            trechos.append(atual)
            atual = ""
    if atual:
        trechos.append(atual)
    return trechos


def influencia(codificar: Any, consulta: str, q: np.ndarray, jogo: np.ndarray) -> list[dict[str, Any]]:
    """Queda do cosseno com o jogo ao tirar cada parte da consulta (negativa: a parte afastava)."""
    partes = dividir_consulta(consulta)
    if len(partes) < 2:
        return []
    base = float(q @ jogo)
    saida = []
    for i, parte in enumerate(partes):
        resto = " ".join(partes[:i] + partes[i + 1:])
        saida.append({"texto": parte, "queda": base - float(codificar(resto) @ jogo)})
    maior = max(abs(p["queda"]) for p in saida) or 1.0
    for p in saida:
        p["int"] = abs(p["queda"]) / maior
    return saida


def montar_mapa(vizinhos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Posição de cada jogo em volta da consulta: distância pelo cosseno, ângulo só para espalhar."""
    cos = [v["cosseno"] for v in vizinhos]
    maior, menor = max(cos), min(cos)
    n = len(vizinhos)
    for i, v in enumerate(vizinhos):
        frac = (maior - v["cosseno"]) / (maior - menor) if maior > menor else 0.0
        raio = RAIO_MIN + frac * (RAIO_MAX - RAIO_MIN)
        # salto de ~3/8 de volta: posições seguidas do ranking não ficam lado a lado
        passo = next(p for p in (3, 2, 1) if math.gcd(p, n) == 1)
        ang = -math.pi / 2 + 2 * math.pi * ((i * passo) % n + 0.5) / n
        v["x"] = round(LARGURA / 2 + raio * (LARGURA / 2 - 100) * math.cos(ang), 1)
        v["y"] = round(ALTURA / 2 - 12 + raio * (ALTURA / 2 - 62) * math.sin(ang), 1)
    return vizinhos


def explicar(motor: Any, consulta: str, parent_asin: str, texto: str, catalogo: Any,
             lexico: Any = None) -> dict[str, Any]:
    """Dados do bloco neural; nunca levanta: sem modelo ou sem vetor, devolve ``erro``."""
    try:
        return _explicar(motor, consulta, parent_asin, texto, catalogo, lexico)
    except Exception as exc:  # defensivo: a demo não pode cair por causa da explicação
        return {"erro": f"Não foi possível calcular a explicação neural: {exc}"}


def _explicar(motor: Any, consulta: str, parent_asin: str, texto: str, catalogo: Any, lexico: Any) -> dict[str, Any]:
    codificar = motor._carregar_codificador()
    if codificar is None:
        return {"erro": "O modelo neural não está carregado nesta máquina."}
    linha = np.flatnonzero(motor.asins == parent_asin)
    if not len(linha):
        return {"erro": "Este jogo não tem vetor no índice neural."}
    jogo = np.asarray(motor.matriz[int(linha[0])], dtype=np.float32)
    q = codificar(consulta)
    cosseno = float(q @ jogo)

    ocultos = len(motor.ocultos)
    res = motor._sem_ocultos(motor.buscar_vetor(q, TOP + ocultos), TOP)
    posicao = next((r.posicao for r in res if r.parent_asin == parent_asin), None)
    no_lexico = {r.parent_asin: r.posicao for r in lexico.buscar(consulta, TOP)} if lexico is not None else {}

    mostrados = [(r.parent_asin, r.posicao, r.score) for r in res[:N_VIZINHOS]]
    if parent_asin not in {a for a, _, _ in mostrados}:
        mostrados.append((parent_asin, posicao, cosseno))
    vizinhos = []
    for asin, pos, score in mostrados:
        item = catalogo.obter_item(asin) or {}
        vizinhos.append({"parent_asin": asin, "titulo": item.get("titulo") or asin, "imagem": item.get("imagem"),
                         "posicao": pos, "cosseno": float(score), "atual": asin == parent_asin,
                         "pos_lexico": no_lexico.get(asin)})

    todos = dividir_texto(texto)
    trechos = [{"texto": t, "cosseno": float(q @ codificar(t)), "destaque": 0} for t in todos[:MAX_TRECHOS]]
    ordem = sorted(trechos, key=lambda t: -t["cosseno"])
    for i, t in enumerate(ordem[:min(N_DESTAQUES, max(1, len(trechos) // 2))]):
        t["destaque"] = i + 1
    partes = influencia(codificar, consulta, q, jogo)
    principal = max(partes, key=lambda p: p["queda"], default=None)
    return {
        "erro": None, "vetores": motor.vetores, "cosseno": cosseno, "posicao": posicao, "partes": partes,
        "principal": principal if principal and principal["queda"] > 0 else None,
        "vizinhos": montar_mapa(vizinhos), "largura": LARGURA, "altura": ALTURA,
        "tem_lexico": lexico is not None,
        "trechos": trechos, "trechos_fora": max(0, len(todos) - MAX_TRECHOS),
    }
