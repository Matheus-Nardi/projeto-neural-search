"""Montagem da explicação léxica (TF-IDF e BM25) para a página de detalhes do jogo (T14).

Os motores calculam as contribuições por termo (``explicar``); aqui só se prepara
o que a tela mostra: posição no top 100, tabela e o texto com destaque.
"""

from __future__ import annotations

from typing import Any
from urllib.parse import quote, quote_plus, urlencode

from markupsafe import Markup, escape

from src.web.motores import rotulo_motor

METODOS_LEXICOS = ("tfidf", "bm25")
# Valor de ``?catalogo=`` que liga o catálogo com reviews (T17); o padrão é sem reviews
CATALOGO_COM = "com"
TOP_POSICAO = 100
# Limite do trecho da consulta que vai no link (o servidor aceita ~16 KB de requisição)
LIMITE_QUERY_NO_LINK = 6000
# Uma cor por termo (paleta validada para daltonismo); do 7º em diante, cinza
CORES_TERMOS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#4a3aa7", "#e87ba4")
COR_OUTROS = "#9aa3a8"


def parametros_query(consulta: str, metodo: str = "", catalogo: str = "") -> str:
    """Codifica ``q`` (e ``metodo``) para URL, truncando consultas enormes.

    Consultas muito longas (ex.: 2000 emojis = ~24 mil caracteres codificados)
    são truncadas no link para não estourar o limite de linha do servidor.
    """
    consulta = (consulta or "").strip()
    total = 0
    corte = len(consulta)
    for i, ch in enumerate(consulta):
        total += len(quote_plus(ch))
        if total > LIMITE_QUERY_NO_LINK:
            corte = i
            break
    params = {"q": consulta[:corte].strip()}
    if metodo:
        params["metodo"] = metodo
    if catalogo in (CATALOGO_COM, "sem"):
        params["catalogo"] = catalogo
    return urlencode(params)


def link_jogo(parent_asin: str, consulta: str = "", metodo: str = "", catalogo: str = "") -> str:
    """Monta ``/jogo/{asin}`` levando a consulta, o método e o catálogo (codificados)."""
    base = f"/jogo/{quote(str(parent_asin), safe='')}"
    if not (consulta or "").strip():
        return base
    return f"{base}?{parametros_query(consulta, metodo, catalogo)}"


def link_aba_jogo(
    parent_asin: str,
    aba: str = "detalhes",
    consulta: str = "",
    metodo: str = "",
    catalogo: str = "",
) -> str:
    """Monta o link de uma aba da página do jogo preservando busca e método."""
    base = f"/jogo/{quote(str(parent_asin), safe='')}"
    partes: list[str] = []
    if aba == "comparar":
        partes.append("aba=comparar")
    consulta_limpa = (consulta or "").strip()
    metodo_limpo = (metodo or "").strip()
    if consulta_limpa:
        partes.append(parametros_query(consulta_limpa, metodo_limpo, catalogo))
    elif metodo_limpo:
        partes.append(urlencode({"metodo": metodo_limpo}))
    return f"{base}?{'&'.join(partes)}" if partes else base


def atribuir_cores(termos: list[dict[str, Any]], cores: dict[str, str]) -> None:
    """Dá uma cor a cada termo novo, na ordem recebida (maior contribuição primeiro).

    ``cores`` é compartilhado entre os métodos para a mesma palavra manter a cor.
    """
    for t in termos:
        termo = str(t["termo"])
        if termo not in cores:
            cores[termo] = CORES_TERMOS[len(cores)] if len(cores) < len(CORES_TERMOS) else COR_OUTROS


def montar_fatias(termos: list[dict[str, Any]], cores: dict[str, str]) -> list[dict[str, Any]]:
    """Fatias da barra de composição do score; os termos cinza viram uma só."""
    fatias: list[dict[str, Any]] = []
    resto: list[dict[str, Any]] = []
    for t in termos:
        cor = cores.get(str(t["termo"]), COR_OUTROS)
        if cor == COR_OUTROS:
            resto.append(t)
        else:
            fatias.append({"rotulo": t["termo"], "percentual": float(t["percentual"]), "cor": cor})
    if resto:
        rotulo = resto[0]["termo"] if len(resto) == 1 else f"outras {len(resto)}"
        total = sum(float(t["percentual"]) for t in resto)
        fatias.append({"rotulo": rotulo, "percentual": total, "cor": COR_OUTROS})
    return fatias


def renderizar_destaque(
    texto: str,
    trechos: list[dict[str, Any]],
    cores: dict[str, str] | None = None,
) -> Markup:
    """Devolve o texto escapado com ``<mark>`` nos trechos, sem HTML quebrado.

    ``trechos`` traz posições ``[inicio, fim)`` no texto original e a contribuição do
    termo. Unigramas e bigramas podem se sobrepor: o texto é cortado em segmentos nas
    fronteiras de todos os trechos e cada segmento vira no máximo UMA marcação (sem
    ``<mark>`` aninhado). A intensidade do segmento é a maior contribuição, relativa
    à maior contribuição entre os trechos; o ``title`` lista os termos que o cobrem.
    Todo o texto passa por ``escape``: nada do catálogo ou da consulta vira HTML.
    """
    validos = [
        t for t in trechos if 0 <= int(t["inicio"]) < int(t["fim"]) <= len(texto)
    ]
    if not validos:
        return Markup(escape(texto))

    maximo = max(float(t["contribuicao"]) for t in validos) or 1.0
    pontos = sorted({0, len(texto), *(int(t["inicio"]) for t in validos), *(int(t["fim"]) for t in validos)})

    por_inicio = sorted(validos, key=lambda t: int(t["inicio"]))
    ativos: list[dict[str, Any]] = []
    proximo = 0
    partes: list[str] = []
    for a, b in zip(pontos, pontos[1:]):
        while proximo < len(por_inicio) and int(por_inicio[proximo]["inicio"]) <= a:
            ativos.append(por_inicio[proximo])
            proximo += 1
        ativos = [t for t in ativos if int(t["fim"]) > a]
        pedaco = str(escape(texto[a:b]))
        if not ativos:
            partes.append(pedaco)
            continue
        cobrindo = sorted(ativos, key=lambda t: (-float(t["contribuicao"]), str(t["termo"])))
        intensidade = float(cobrindo[0]["contribuicao"]) / maximo
        titulo = "; ".join(
            f"{t['termo']}: {float(t['contribuicao']):.4f}" for t in cobrindo[:4]
        )
        classe = "destaque destaque-bigrama" if any(
            t.get("tipo") == "bigrama" for t in cobrindo
        ) else "destaque"
        estilo = f"--int:{intensidade:.3f}"
        if cores:
            estilo += f";--cor:{cores.get(str(cobrindo[0]['termo']), COR_OUTROS)}"
        partes.append(
            f'<mark class="{classe}" style="{estilo}" '
            f'title="{escape(titulo)}">{pedaco}</mark>'
        )
    return Markup("".join(partes))


def _formatar_parametros(parametros: dict[str, Any]) -> list[tuple[str, str]]:
    saida: list[tuple[str, str]] = []
    for nome, valor in parametros.items():
        if isinstance(valor, (list, tuple)):
            valor = "(" + ", ".join(str(v) for v in valor) + ")"
        saida.append((nome, "—" if valor is None else str(valor)))
    return saida


def posicao_no_top(buscador: Any, consulta: str, parent_asin: str) -> int | None:
    """Posição (1-based) do jogo no top 100 do motor para a consulta, ou ``None``."""
    for res in buscador.buscar(consulta, TOP_POSICAO):
        if res.parent_asin == parent_asin:
            return int(res.posicao)
    return None


def montar_bloco(
    registro: Any,
    nome_motor: str,
    consulta: str,
    parent_asin: str,
    texto: str,
    cores: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Prepara o bloco de um motor léxico; nunca levanta (motor ausente vira aviso)."""
    bloco: dict[str, Any] = {
        "metodo": nome_motor,
        "rotulo": rotulo_motor(nome_motor),
        "disponivel": False,
        "erro": None,
    }
    if nome_motor not in registro:
        bloco["erro"] = "Motor indisponível nesta instância (índice não carregado)."
        return bloco

    motor = registro.obter(nome_motor)
    if not callable(getattr(motor, "explicar", None)):
        bloco["erro"] = "Este motor não oferece explicação por termo."
        return bloco

    try:
        exp = motor.explicar(consulta, parent_asin, texto)
        posicao = posicao_no_top(motor, consulta, parent_asin)
    except KeyError:
        bloco["erro"] = "Este jogo não está no índice carregado do motor."
        return bloco
    except Exception as exc:  # defensivo: a página não pode cair por causa do motor
        bloco["erro"] = f"Falha ao explicar: {exc}"
        return bloco

    cores = {} if cores is None else cores
    atribuir_cores(exp["termos"], cores)
    bloco.update(
        {
            "disponivel": True,
            "score": float(exp["score"]),
            "posicao": posicao,
            "termos": exp["termos"],
            "sem_contribuicao": exp["sem_contribuicao"],
            "parametros": _formatar_parametros(exp["parametros"]),
            "fatias": montar_fatias(exp["termos"], cores),
            "cores": cores,
            "texto_destacado": renderizar_destaque(texto, exp["trechos"], cores),
            "n_trechos": len(exp["trechos"]),
        }
    )
    return bloco
