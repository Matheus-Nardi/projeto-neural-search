"""Estado completo do treino em disco, para retomar depois de uma queda de energia.

Guarda pesos mestres fp32, médias móveis do AdamW, taxa de aprendizado, escala da perda,
geradores aleatórios e o passo. A gravação é atômica: escreve em ``.tmp``, força para o
disco (fsync) e só então troca o nome; o estado anterior fica em ``estado_ant.pt``. Assim,
uma queda no meio da gravação nunca deixa o treino sem um estado válido.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch

ATUAL, ANTERIOR = "estado.pt", "estado_ant.pt"


def _fsync(caminho: Path) -> None:
    fd = os.open(caminho, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def salvar_estado(pasta: Path, otim, agenda, escala, passo: int, melhor: float, receita: dict) -> None:
    pasta = Path(pasta)
    est = {"passo": passo, "melhor": melhor, "receita": receita,
           "pesos": otim.cpu, "adam": otim.opt.state_dict(), "agenda": agenda.last_epoch,
           "escala": escala.escala, "passos_ok": escala._passos_ok,
           "rng_cpu": torch.get_rng_state(),
           "rng_cuda": torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None}
    tmp = pasta / "estado.tmp"
    # os gradientes (.grad) não entram: só os valores dos pesos
    est["pesos"] = [c.detach() for c in otim.cpu]
    with open(tmp, "wb") as f:
        torch.save(est, f)
        f.flush()
        os.fsync(f.fileno())
    if (pasta / ATUAL).exists():
        os.replace(pasta / ATUAL, pasta / ANTERIOR)
    os.replace(tmp, pasta / ATUAL)
    _fsync(pasta)


def ler_estado(pasta: Path, receita: dict) -> dict | None:
    """Estado mais novo que abrir sem erro; None se não houver. Receita diferente é erro."""
    for nome in (ATUAL, ANTERIOR):
        arq = Path(pasta) / nome
        if not arq.exists():
            continue
        try:
            est = torch.load(arq, map_location="cpu", weights_only=True, mmap=True)
        except Exception as e:  # noqa: BLE001 - arquivo truncado pela queda: tenta o anterior
            print(json.dumps({"aviso": f"{nome} ilegível: {e!r}"}), flush=True)
            continue
        dif = {k: (est["receita"].get(k), v) for k, v in receita.items() if est["receita"].get(k) != v}
        if dif:
            raise SystemExit(f"{arq} é de outra receita: {dif}. Apague-o para começar do zero.")
        return est
    return None


@torch.no_grad()
def aplicar_estado(est: dict, otim, agenda, escala) -> None:
    if len(est["pesos"]) != len(otim.cpu):
        raise SystemExit("estado incompatível: número de parâmetros diferente")
    for c, p, v in zip(otim.cpu, otim.gpu, est["pesos"]):
        c.copy_(v)
        p.copy_(c)
    otim.opt.load_state_dict(est["adam"])
    ir_para_passo(agenda, est["agenda"])
    escala.escala, escala._passos_ok = est["escala"], est["passos_ok"]
    torch.set_rng_state(est["rng_cpu"])
    if est["rng_cuda"] is not None and torch.cuda.is_initialized():
        torch.cuda.set_rng_state(est["rng_cuda"])


def ir_para_passo(agenda, n: int) -> None:
    """Coloca a agenda de taxa de aprendizado (LambdaLR) como se tivesse dado ``n`` passos."""
    agenda.last_epoch = n
    lrs = [base * f(n) for base, f in zip(agenda.base_lrs, agenda.lr_lambdas)]
    for g, lr in zip(agenda.optimizer.param_groups, lrs):
        g["lr"] = lr
    agenda._last_lr = lrs


def salvar_modelo(modelo, destino: Path) -> None:
    """``modelo.save`` sem janela em que o único modelo salvo esteja pela metade."""
    destino = Path(destino)
    tmp, ant = destino.with_name(destino.name + ".tmp"), destino.with_name(destino.name + ".ant")
    shutil.rmtree(tmp, ignore_errors=True)
    modelo.save(str(tmp))
    for a in tmp.rglob("*"):
        if a.is_file():
            _fsync(a)
    shutil.rmtree(ant, ignore_errors=True)
    if destino.exists():
        os.replace(destino, ant)
    os.replace(tmp, destino)
    _fsync(destino.parent)
    shutil.rmtree(ant, ignore_errors=True)


def salvar_json(obj, destino: Path) -> None:
    destino = Path(destino)
    tmp = destino.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, destino)
