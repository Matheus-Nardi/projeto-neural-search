"""Fixtures compartilhados do pytest."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.gerar import gerar_todos


@pytest.fixture(scope="session")
def dir_fixtures(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Diretório temporário populado com todos os artefatos sintéticos."""
    destino = tmp_path_factory.mktemp("artefatos_sinteticos")
    gerar_todos(destino)
    return destino
