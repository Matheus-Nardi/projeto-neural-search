"""Seleção de negativos difíceis (TopK-PercPos) com ranking feito à mão."""

from __future__ import annotations

import numpy as np

from src.neural.negativos import selecionar


def test_filtra_antes_de_cortar():
    # catálogo de 10 jogos; jogo 0 é o positivo (nota 0,50); jogos 1 e 2 têm o mesmo título dele
    tid = np.array([7, 7, 7, 1, 2, 3, 4, 5, 6, 8])
    top_i = np.array([[3, 1, 0, 4, 2, 5, 6, 7, 8, 9]])
    top_s = np.array([[0.60, 0.55, 0.50, 0.49, 0.47, 0.46, 0.40, 0.30, 0.20, 0.10]])
    s_pos = np.array([0.50])
    alvo = np.array([0])
    # 95% de 0,50 = 0,475 -> 3 (0,60) e 4 (0,49) caem pela nota; 1 e 2 pelo título; 0 é o próprio
    esc, cont, prof, _ = selecionar(top_i, top_s, alvo, s_pos, tid, n_neg=2, fim=2,
                                 frac_pos=0.95, rng=np.random.default_rng(0))
    assert sorted(esc[0].tolist()) == [5, 6]          # os 2 primeiros válidos, longe do topo
    assert cont == {"titulo": 2, "nota": 2, "completados": 0}
    assert prof.tolist() == [7]                       # o 2º válido está na 7ª posição


def test_completa_com_aleatorios_sem_repetir_nem_o_positivo():
    tid = np.arange(50)
    top_i = np.array([[0, 1, 2]])
    top_s = np.array([[0.9, 0.89, 0.88]])            # todos acima de 95% do positivo
    esc, cont, _, _ = selecionar(top_i, top_s, np.array([0]), np.array([0.5]), tid, n_neg=3, fim=50,
                              frac_pos=0.95, rng=np.random.default_rng(1))
    assert cont["completados"] == 1
    assert 0 not in esc[0] and len(set(esc[0].tolist())) == 3
