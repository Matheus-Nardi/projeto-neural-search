"""Treinar 10 passos direto == treinar 6, 'cair', retomar e treinar mais 4 (na CPU, modelo mínimo)."""
import types

import pytest
import torch

from src.neural.estado_treino import ANTERIOR, ATUAL, aplicar_estado, ir_para_passo, ler_estado, salvar_estado

REC = {"lr": 0.01, "lote": 4}


def montar():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Dropout(0.3), torch.nn.Linear(16, 1))
    cpu = [p.detach().clone().requires_grad_(False) for p in m.parameters()]
    for c in cpu:
        c.grad = torch.zeros_like(c)
    opt = torch.optim.AdamW([{"params": cpu[::2], "weight_decay": 0.01}, {"params": cpu[1::2], "weight_decay": 0.0}], lr=0.01)
    otim = types.SimpleNamespace(gpu=list(m.parameters()), cpu=cpu, opt=opt)
    ag = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, (10 - s) / 10))
    return m, otim, ag, types.SimpleNamespace(escala=1024.0, _passos_ok=0)


def passos(m, otim, ag, esc, ini, fim):
    for i in range(ini, fim):
        x = torch.randn(4, 8, generator=torch.Generator().manual_seed(i))
        for p in otim.gpu:
            p.grad = None
        m(x).pow(2).mean().backward()
        for p, c in zip(otim.gpu, otim.cpu):
            c.grad.copy_(p.grad)
        otim.opt.step(); ag.step(); esc._passos_ok += 1
        with torch.no_grad():
            for p, c in zip(otim.gpu, otim.cpu):
                p.copy_(c)


def test_retomar_da_o_mesmo_resultado(tmp_path):
    direto = montar(); passos(*direto, 0, 10)
    a = montar(); passos(*a, 0, 6)
    salvar_estado(tmp_path, a[1], a[2], a[3], 6, 0.5, REC)
    b = montar()
    with torch.no_grad():
        for p in b[1].gpu:
            p.zero_()                          # garante que os pesos vêm do estado
    est = ler_estado(tmp_path, REC)
    assert est["passo"] == 6 and est["melhor"] == 0.5
    aplicar_estado(est, b[1], b[2], b[3])
    assert b[3]._passos_ok == 6
    passos(*b, 6, 10)
    for x, y in zip(direto[1].cpu, b[1].cpu):
        assert torch.equal(x, y)
    assert direto[2].get_last_lr() == b[2].get_last_lr()


def test_arquivo_truncado_usa_o_anterior(tmp_path):
    a = montar(); passos(*a, 0, 2); salvar_estado(tmp_path, a[1], a[2], a[3], 2, 0.1, REC)
    passos(*a, 2, 4); salvar_estado(tmp_path, a[1], a[2], a[3], 4, 0.2, REC)
    assert (tmp_path / ANTERIOR).exists()
    b = (tmp_path / ATUAL).read_bytes(); (tmp_path / ATUAL).write_bytes(b[: len(b) // 2])
    assert ler_estado(tmp_path, REC)["passo"] == 2


def test_receita_diferente_e_sem_estado(tmp_path):
    assert ler_estado(tmp_path, REC) is None
    a = montar(); passos(*a, 0, 1); salvar_estado(tmp_path, a[1], a[2], a[3], 1, 0.1, REC)
    with pytest.raises(SystemExit):
        ler_estado(tmp_path, {**REC, "lr": 0.02})


def test_ir_para_passo_igual_a_dar_os_passos():
    a = montar(); passos(*a, 0, 7)
    b = montar(); ir_para_passo(b[2], 7)
    assert a[2].get_last_lr() == b[2].get_last_lr() and b[1].opt.param_groups[0]["lr"] == a[1].opt.param_groups[0]["lr"]
