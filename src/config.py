"""Configuração central de caminhos e constantes do experimento.

Todos os scripts e módulos devem importar os caminhos de dados daqui
em vez de montar caminhos relativos manualmente.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def descobrir_raiz_principal(caminho_inicial: Path | None = None) -> Path:
    """Retorna a raiz do repositório principal, mesmo dentro de um worktree.

    Ordem de resolução:
    1. Variável de ambiente ``PROJETO_RAIZ`` (se definida).
    2. ``git rev-parse --git-common-dir`` (aponta para o ``.git`` principal).
    3. Diretório pai de ``src/`` (fallback para ambientes sem Git, como Docker).
    """
    raiz_env = os.environ.get("PROJETO_RAIZ", "").strip()
    if raiz_env:
        return Path(raiz_env).expanduser().resolve()

    base = (caminho_inicial or Path(__file__).resolve().parent).resolve()
    if base.is_file():
        base = base.parent

    # Em um worktree, --git-common-dir devolve o diretório .git do repositório principal.
    for cmd in (
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        ["git", "rev-parse", "--git-common-dir"],
    ):
        try:
            proc = subprocess.run(
                cmd,
                cwd=base,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            break

        if proc.returncode == 0:
            saida = proc.stdout.strip()
            if saida:
                git_common_dir = Path(saida)
                if not git_common_dir.is_absolute():
                    git_common_dir = (base / git_common_dir).resolve()
                return git_common_dir.parent

    return Path(__file__).resolve().parent.parent


def obter_raw(raiz: Path | None = None) -> Path:
    """Retorna o diretório de dados brutos (sobrescrevível por ``PROJETO_RAW``)."""
    raw_env = os.environ.get("PROJETO_RAW", "").strip()
    if raw_env:
        return Path(raw_env).expanduser().resolve()
    return (raiz or RAIZ) / "raw"


def obter_artefatos(raiz: Path | None = None) -> Path:
    """Retorna o diretório de artefatos gerados (sobrescrevível por ``PROJETO_ARTEFATOS``)."""
    art_env = os.environ.get("PROJETO_ARTEFATOS", "").strip()
    if art_env:
        return Path(art_env).expanduser().resolve()
    return (raiz or RAIZ) / "artefatos"


# Caminhos principais
RAIZ: Path = descobrir_raiz_principal()
RAW: Path = obter_raw(RAIZ)
ARTEFATOS: Path = obter_artefatos(RAIZ)
RESULTADOS: Path = ARTEFATOS / "resultados"
VETORES: Path = ARTEFATOS / "vetores"

# Divisão temporal oficial (timestamps em milissegundos, UTC):
# - treino:    timestamp < TS_FIM_TREINO              (< 2021-08-11)
# - validação: TS_FIM_TREINO <= timestamp < TS_FIM_VAL (2021-08-11 a 2022-07-16)
# - teste:     TS_FIM_VAL <= timestamp < TS_FIM_TESTE  (2022-07-16 a 2023-04-01)
TS_FIM_TREINO: int = 1628643414042
TS_FIM_VAL: int = 1658002729837
TS_FIM_TESTE: int = 1680307200000

# Parâmetros fixos definidos em docs/tarefas.md
CATEGORIA_JOGOS: str = "Games"
TAMANHO_MIN_CONSULTA: int = 100
NOTA_MIN_RELEVANTE: int = 4
TOP_K_PADRAO: int = 100
KS_AVALIACAO: tuple[int, ...] = (5, 10, 20, 100)
DUCKDB_MEMORY_LIMIT: str = "5GB"
