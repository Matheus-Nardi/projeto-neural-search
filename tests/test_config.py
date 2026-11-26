"""Testes para src/config.py (resolução de caminhos em worktree e variáveis de ambiente)."""

from __future__ import annotations

import importlib
import subprocess
from pathlib import Path

from src import config


def test_constantes_divisao_temporal() -> None:
    assert config.TS_FIM_TREINO == 1628643414042
    assert config.TS_FIM_VAL == 1658002729837
    assert config.TS_FIM_TESTE == 1680307200000
    assert config.TS_FIM_TREINO < config.TS_FIM_VAL < config.TS_FIM_TESTE


def test_raw_resolve_para_repositorio_principal() -> None:
    proc = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    raiz_principal_esperada = Path(proc.stdout.strip()).resolve().parent

    assert config.RAIZ == raiz_principal_esperada
    assert config.RAW == raiz_principal_esperada / "raw"
    assert config.ARTEFATOS == raiz_principal_esperada / "artefatos"
    assert config.RAW.is_dir()


def test_sobrescrita_por_variaveis_de_ambiente(monkeypatch, tmp_path: Path) -> None:
    raiz_fake = tmp_path / "repo_fake"
    raw_fake = tmp_path / "dados_raw"
    art_fake = tmp_path / "saida_artefatos"

    monkeypatch.setenv("PROJETO_RAIZ", str(raiz_fake))
    assert config.descobrir_raiz_principal() == raiz_fake.resolve()
    assert config.obter_raw(raiz_fake.resolve()) == raiz_fake.resolve() / "raw"
    assert config.obter_artefatos(raiz_fake.resolve()) == raiz_fake.resolve() / "artefatos"

    monkeypatch.setenv("PROJETO_RAW", str(raw_fake))
    monkeypatch.setenv("PROJETO_ARTEFATOS", str(art_fake))
    importlib.reload(config)
    try:
        assert config.RAIZ == raiz_fake.resolve()
        assert config.RAW == raw_fake.resolve()
        assert config.ARTEFATOS == art_fake.resolve()
    finally:
        monkeypatch.delenv("PROJETO_RAIZ", raising=False)
        monkeypatch.delenv("PROJETO_RAW", raising=False)
        monkeypatch.delenv("PROJETO_ARTEFATOS", raising=False)
        importlib.reload(config)


def test_descobrir_raiz_em_worktree_de_teste(tmp_path: Path, monkeypatch) -> None:
    """Cria um repositório Git e um worktree temporários para validar a resolução."""
    monkeypatch.delenv("PROJETO_RAIZ", raising=False)

    repo = tmp_path / "principal"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "teste@example.invalid"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Teste"], cwd=repo, check=True)
    (repo / "README.md").write_text("teste\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "inicial"], cwd=repo, check=True, capture_output=True)

    wt = tmp_path / "worktree_teste"
    subprocess.run(
        ["git", "worktree", "add", "-b", "branch-teste", str(wt)],
        cwd=repo,
        check=True,
        capture_output=True,
    )

    raiz_detectada = config.descobrir_raiz_principal(wt)
    assert raiz_detectada == repo.resolve()
    assert config.obter_raw(raiz_detectada) == repo.resolve() / "raw"
