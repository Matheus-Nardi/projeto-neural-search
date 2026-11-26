"""Utilitários de texto para títulos de jogos e detecção de menção ao título.

Funções reutilizáveis entre a geração dos arquivos base (T01) e o modo
"sem cola" (T09).
"""

from __future__ import annotations

import re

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

    Passos: remove sufixos de plataforma/formato no fim, converte para
    minúsculas, remove pontuação e colapsa espaços.
    """
    sem_sufixo = remover_sufixo_plataforma(titulo)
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
    texto_limpo = normalizar_texto(texto_consulta)
    if not texto_limpo:
        return False
    return f" {titulo_limpo} " in f" {texto_limpo} "
