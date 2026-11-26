"""Utilitários de texto para limpeza de HTML, títulos e detecção de menção ao título.

Funções reutilizáveis entre a geração dos arquivos base (T01) e o modo
"sem cola" (T09).
"""

from __future__ import annotations

import html
import re

# Nomes de tags HTML reais reconhecidas para limpeza. Restringir a nomes reais
# evita apagar usos literais de "<...>" em nomes de jogos (ex.: "<Infinite Stratos>")
# ou expressões matemáticas/emoticons (ex.: "<3", "a < b").
_TAGS_HTML_REAIS = (
    "a", "abbr", "address", "article", "aside", "b", "bdi", "bdo",
    "big", "blockquote", "body", "br", "button", "caption", "center",
    "cite", "code", "col", "colgroup", "data", "dd", "del", "details",
    "dfn", "div", "dl", "dt", "em", "figcaption", "figure", "font",
    "footer", "h1", "h2", "h3", "h4", "h5", "h6", "head", "header",
    "hgroup", "hr", "html", "i", "iframe", "img", "ins", "kbd", "label",
    "legend", "li", "link", "main", "map", "mark", "menu", "meta",
    "nav", "nobr", "noscript", "ol", "p", "pre", "q", "rp", "rt",
    "ruby", "s", "samp", "script", "section", "small", "source", "span",
    "strike", "strong", "style", "sub", "summary", "sup", "table",
    "tbody", "td", "tfoot", "th", "thead", "time", "title", "tr", "tt",
    "u", "ul", "var", "video", "wbr",
)

_GRUPO_TAGS_HTML = "|".join(_TAGS_HTML_REAIS)

# Comentários HTML (<!-- ... -->)
_RE_COMENTARIO_HTML = re.compile(r"<!--.*?-->", re.DOTALL)

# Atributo HTML no formato nome=valor (com aspas duplas, simples ou sem aspas)
_ATRIBUTO_HTML = r"""\s+[a-zA-Z_:][a-zA-Z0-9_.:-]*\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'=<>`]+)"""

# Marca HTML real: sem espaço entre "<" e o nome da tag (como na especificação HTML5),
# aceitando fechamento direto (<br />, </p>, <b>) ou atributos nome=valor (<a href="...">).
_RE_MARCA_HTML = re.compile(
    rf"</?(?:{_GRUPO_TAGS_HTML})\b(?:{_ATRIBUTO_HTML})*\s*/?>",
    re.IGNORECASE | re.DOTALL,
)

# Entidade &nbsp; com capitalização irregular (ex.: "&Nbsp;" nos metadados da Amazon)
_RE_NBSP_CI = re.compile(r"&nbsp;", re.IGNORECASE)

# Candidatos a entidades HTML (nomeadas ou numéricas) para detecção diagnóstica
_RE_ENTIDADE_CANDIDATA = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]{1,31});")

# Termos comuns de plataforma, mídia, região ou condição que aparecem como
# sufixo nos títulos de jogos da Amazon (após hífen ou entre parênteses).
_TERMOS_PLATAFORMA = (
    r"play\s*station(?:\s*(?:1|2|3|4|5|vita|portable))?",
    r"sony\s+play\s*station(?:\s*(?:1|2|3|4|5|vita|portable))?",
    r"sony\s+psp",
    r"ps\s*(?:1|2|3|4|5|x|p|vita)",
    r"psvita",
    r"xbox(?:\s*(?:360|one(?:\s*[sx])?|series\s*[sx](?:\s*/\s*x)?|live))?",
    r"nintendo\s*(?:switch|wii\s*u|wii|3ds|2ds|ds|64|nes|super\s*nes|snes|gamecube|game\s*boy(?:\s*(?:advance|color))?)",
    r"super\s*nes",
    r"super\s*nintendo",
    r"snes",
    r"nes",
    r"n64",
    r"nsw",
    r"wii\s*u",
    r"wii",
    r"3ds",
    r"2ds",
    r"nds",
    r"ds",
    r"gba",
    r"gbc",
    r"game\s*boy(?:\s*(?:advance|color))?",
    r"game\s*cube",
    r"sega\s*(?:genesis|saturn|dreamcast|master\s*system|cd|game\s*gear)",
    r"dreamcast",
    r"genesis",
    r"atari(?:\s*(?:2600|5200|7800|jaguar|lynx))?",
    r"pc(?:\s*/\s*mac)?(?:\s+(?:cd|dvd|download|digital|steam|game))?",
    r"mac(?:\s*/\s*pc)?(?:\s+(?:download|cd|dvd))?",
    r"windows(?:\s*(?:95|98|xp|vista|7|8|10|11))?",
    r"linux",
    r"steam(?:\s+pc)?",
    r"origin",
    r"ubisoft\s+connect",
    r"epic\s+games",
    r"battle\.?net",
    r"macintosh",
    r"android",
    r"ios",
    r"oculus(?:\s*(?:quest|rift))?",
    r"meta\s+quest",
    r"stadia",
    r"digital(?:\s+code|\s+download)?",
    r"online\s+game\s+code",
    r"download",
    r"renewed",
    r"refurbished",
    r"jewel\s+case",
    r"uk(?:\s+import)?",
    r"japan(?:ese)?(?:\s+import)?(?:\s+video\s*game)?",
    r"european\s+version",
    r"import",
    r"video\s*game(?:\s+software)?",
    r"cd[\s-]*rom",
    r"dvd[\s-]*rom",
    r"blu[\s-]*ray",
)

_GRUPO_PLATAFORMA = "(?:" + "|".join(_TERMOS_PLATAFORMA) + ")"

# Colchetes no final do título na Amazon (ex.: [Download], [Digital Code], [Japan Import], [PS4]).
_RE_SUFIXO_COLCHETE = re.compile(r"\s*\[[^\[\]]+\]\s*$")

# Parênteses no final contendo apenas termos de plataforma/formato/região.
_RE_SUFIXO_PARENTESE = re.compile(
    rf"\s*\(\s*{_GRUPO_PLATAFORMA}(?:[\s/,&+-]+{_GRUPO_PLATAFORMA})*\s*\)\s*$",
    re.IGNORECASE,
)

# Sufixo após separador (" - ", " – ", " — ", " | ") contendo apenas plataforma/formato/região.
_RE_SUFIXO_SEPARADOR = re.compile(
    rf"\s+[-–—|]\s+{_GRUPO_PLATAFORMA}(?:[\s/,&+-]+{_GRUPO_PLATAFORMA})*\s*$",
    re.IGNORECASE,
)

# Pontuação substituída por espaço na normalização (mantém letras e dígitos Unicode).
_RE_NAO_ALFANUM = re.compile(r"[^\w]+", re.UNICODE)
_RE_UNDERSCORE = re.compile(r"_+")


def limpar_html(texto: str) -> str:
    """Remove marcas HTML reais, decodifica entidades e normaliza espaços.

    Ordem de etapas:
    1. Substitui comentários e marcas HTML reais (ex.: ``<br />``, ``<p>``, ``<b>``,
       ``<a href="...">``) por espaço, sem tocar em usos literais de ``<``
       (ex.: ``<3``, ``a < b``, ``<Infinite Stratos>``).
    2. Decodifica entidades HTML (ex.: ``&amp;``, ``&#34;``, ``&lt;``, ``&Nbsp;``).
       Rodar depois da remoção de tags garante que ``&lt;3`` vire ``<3`` e que
       texto escapado como ``&lt;link>`` não seja apagado como tag.
    3. Normaliza todos os espaços resultantes (colapsa espaços, quebras de linha e
       ``\\xa0`` em espaço simples).
    """
    if not texto:
        return ""
    limpo = _RE_COMENTARIO_HTML.sub(" ", texto)
    limpo = _RE_MARCA_HTML.sub(" ", limpo)
    limpo = _RE_NBSP_CI.sub(" ", limpo)
    limpo = html.unescape(limpo)
    return " ".join(limpo.split())


def contem_marca_html(texto: str) -> bool:
    """Retorna ``True`` se ``texto`` contiver comentário ou marca HTML real."""
    if not texto:
        return False
    return bool(_RE_COMENTARIO_HTML.search(texto) or _RE_MARCA_HTML.search(texto))


def contem_entidade_html(texto: str) -> bool:
    """Retorna ``True`` se ``texto`` contiver alguma entidade HTML decodificável."""
    if not texto:
        return False
    if _RE_NBSP_CI.search(texto):
        return True
    for m in _RE_ENTIDADE_CANDIDATA.finditer(texto):
        entidade = m.group(0)
        if html.unescape(entidade) != entidade:
            return True
    return False


def remover_sufixo_plataforma(titulo: str) -> str:
    """Remove sufixos de plataforma, mídia, região ou condição do fim de ``titulo``.

    Exemplos:
    - ``"NBA 2K17 - PlayStation 4 [Digital Code]"`` -> ``"NBA 2K17"``
    - ``"Elden Ring (PS5)"`` -> ``"Elden Ring"``
    - ``"The Legend of Zelda - Breath of the Wild - Nintendo Switch"`` ->
      ``"The Legend of Zelda - Breath of the Wild"``
    """
    texto = (titulo or "").strip()
    if not texto:
        return ""

    # Aplica os padrões repetidamente até estabilizar para limpar combinações
    # como "Jogo - Xbox 360 (Renewed) [Digital Code]".
    while True:
        anterior = texto
        texto = _RE_SUFIXO_COLCHETE.sub("", texto).strip()
        texto = _RE_SUFIXO_PARENTESE.sub("", texto).strip()
        texto = _RE_SUFIXO_SEPARADOR.sub("", texto).strip()
        if texto == anterior:
            break

    return texto


def normalizar_texto(texto: str) -> str:
    """Converte para minúsculas, remove pontuação e colapsa espaços."""
    if not texto:
        return ""
    limpo = texto.lower()
    # Remove apóstrofos antes de trocar pontuação por espaço para que
    # "Assassin's" e "Assassins" gerem a mesma forma.
    limpo = limpo.replace("'", "").replace("\u2019", "")
    limpo = _RE_NAO_ALFANUM.sub(" ", limpo)
    limpo = _RE_UNDERSCORE.sub(" ", limpo)
    return " ".join(limpo.split())


def limpar_titulo(titulo: str) -> str:
    """Limpa o título de um jogo para detecção de menção em consultas.

    Passos: limpa HTML, remove sufixos de plataforma/formato no fim, converte
    para minúsculas, remove pontuação e colapsa espaços.
    """
    sem_html = limpar_html(titulo)
    sem_sufixo = remover_sufixo_plataforma(sem_html)
    return normalizar_texto(sem_sufixo)


def consulta_cita_titulo(texto_consulta: str, titulo_jogo: str) -> bool:
    """Retorna ``True`` se o título limpo do jogo aparecer como termo inteiro no texto.

    Usa fronteira de palavras (espaços após normalização) para evitar falsos
    positivos com títulos curtos (ex.: ``"Gun"`` dentro de ``"begun"``).
    Retorna ``False`` se o título limpo ficar vazio.
    """
    titulo_limpo = limpar_titulo(titulo_jogo)
    if not titulo_limpo:
        return False
    texto_limpo = normalizar_texto(limpar_html(texto_consulta))
    if not texto_limpo:
        return False
    return f" {titulo_limpo} " in f" {texto_limpo} "
