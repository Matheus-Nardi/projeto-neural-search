"""AdamW com o estado na RAM da CPU ("offload") e escala de perda para fp16.

Por que existe: treinar o BGE-M3 inteiro com AdamW exige ~9,1 GiB só de pesos,
gradientes e estado do otimizador (16 bytes por parâmetro), mais do que a RTX 3080 tem.
Aqui a GPU guarda só pesos e gradientes (8 B/parâmetro); a CPU guarda a cópia mestre
fp32 e as duas médias móveis do Adam. Matematicamente é o mesmo AdamW: muda só onde
a memória fica, ao custo de copiar gradientes e pesos pela PCIe a cada passo.

Precisão mista fp16: as contas rodam em fp16, mas os pesos ficam em fp32. A perda é
multiplicada por uma escala antes do backward para os gradientes pequenos não virarem 0
em fp16; antes do passo, os gradientes são divididos de volta e, se algum for inf/NaN,
o passo é pulado e a escala cai pela metade.
"""

from __future__ import annotations

import torch


def _sem_decaimento(nome: str) -> bool:
    # Convenção do BERT/XLM-R: bias e LayerNorm não recebem weight decay
    return nome.endswith("bias") or "LayerNorm" in nome or "layer_norm" in nome


class AdamWNaCPU:
    def __init__(self, parametros_nomeados, lr: float, weight_decay: float = 0.01,
                 betas=(0.9, 0.999), eps: float = 1e-8):
        self.gpu: list[torch.nn.Parameter] = []
        self.cpu: list[torch.Tensor] = []
        grupos = {True: [], False: []}
        for nome, p in parametros_nomeados:
            if not p.requires_grad:
                continue
            c = torch.empty(p.shape, dtype=torch.float32, pin_memory=True)
            c.copy_(p.detach())
            c.grad = torch.empty(p.shape, dtype=torch.float32, pin_memory=True)
            self.gpu.append(p)
            self.cpu.append(c)
            grupos[_sem_decaimento(nome)].append(c)
        param_groups = [
            {"params": grupos[False], "weight_decay": weight_decay},
            {"params": grupos[True], "weight_decay": 0.0},
        ]
        try:
            self.opt = torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps, fused=True)
        except (RuntimeError, TypeError):
            self.opt = torch.optim.AdamW(param_groups, lr=lr, betas=betas, eps=eps, foreach=True)

    def n_parametros(self) -> int:
        return sum(c.numel() for c in self.cpu)

    @torch.no_grad()
    def step(self) -> None:
        for p, c in zip(self.gpu, self.cpu):
            if p.grad is None:
                c.grad.zero_()
            else:
                c.grad.copy_(p.grad, non_blocking=True)
        torch.cuda.synchronize()
        self.opt.step()
        for p, c in zip(self.gpu, self.cpu):
            p.copy_(c, non_blocking=True)
        torch.cuda.synchronize()

    def zero_grad(self) -> None:
        for p in self.gpu:
            p.grad = None


class EscalaPerda:
    """Escala dinâmica da perda para fp16 (mesma lógica do GradScaler do PyTorch)."""

    def __init__(self, inicial: float = 2.0**16, intervalo_crescimento: int = 200):
        self.escala = inicial
        self.intervalo = intervalo_crescimento
        self._passos_ok = 0

    @torch.no_grad()
    def desescalar(self, parametros: list[torch.nn.Parameter]) -> bool:
        """Divide os gradientes pela escala. Devolve False se houver inf/NaN."""
        grads = [p.grad for p in parametros if p.grad is not None]
        achou_inf = torch.zeros(1, device=grads[0].device)
        inv = torch.full((1,), 1.0 / self.escala, device=grads[0].device)
        torch._amp_foreach_non_finite_check_and_unscale_(grads, achou_inf, inv)
        return achou_inf.item() == 0

    def atualizar(self, passo_ok: bool) -> None:
        if not passo_ok:
            self.escala /= 2
            self._passos_ok = 0
            return
        self._passos_ok += 1
        if self._passos_ok % self.intervalo == 0:
            self.escala *= 2
