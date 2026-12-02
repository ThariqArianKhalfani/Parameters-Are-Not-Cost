# -*- coding: utf-8 -*-
"""Figura do Estudo B (README 30.149 a 30.153): (a) historico da busca Optuna (validacao a 50 epocas por tentativa, melhor ate o momento, tentativa de base R0), (b) validacao contra a taxa de aprendizado (escala log),
(c) confirmacao a 200 epocas, seeds novas 3 a 5: acuracia de TESTE de R0 (XZ2) e dos hiperparametros selecionados (OPT2), pontos por seed e media. Dados: results/runs_OPT1_w0.jsonl, runs_OPT2_w0.jsonl, runs_XZ2_w0.jsonl.
Grava results/figures_pls/<lang>/fig12_optuna.png. Uso (em code/): FIG_LANG=en python make_fig_optuna.py"""
from __future__ import annotations

import json
import statistics as st

import matplotlib.pyplot as plt

from figs_common import AXIS, C_PLS, GRAY_M, INK, INK2, L, SURF, save, style_ax
import common as C

rd = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()] if p.exists() else []  # noqa: E731
o1 = sorted(rd(C.RESULTS / "runs_OPT1_w0.jsonl"), key=lambda r: int(r["tag"].replace("trial", "")))
o2 = [r for r in rd(C.RESULTS / "runs_OPT2_w0.jsonl") if r["seed"] in (3, 4, 5)]
x2 = [r for r in rd(C.RESULTS / "runs_XZ2_w0.jsonl") if r["tag"] == "pls2028_E200" and r["dataset"] == "cifar10" and r["seed"] in (3, 4, 5)]
base = next(r for r in o1 if r["tag"] == "trial0")
opt = [r for r in o1 if r["tag"] != "trial0"]
n_ = lambda r: int(r["tag"].replace("trial", ""))  # noqa: E731
fig, axs = plt.subplots(1, 3 if o2 and len(x2) == 3 else 2, figsize=(11.6 if o2 else 8.4, 3.7), gridspec_kw={"width_ratios": [1.25, 1.0, 0.8][: 3 if o2 and len(x2) == 3 else 2]})
ax = axs[0]
style_ax(ax, True, False)
ax.axhline(base["val_acc"], color=INK2, lw=1.2, ls="--", zorder=1)
ax.text(len(opt) + 0.4, base["val_acc"], L("R0 (tentativa 0)", "R0 (trial 0)"), color=INK2, fontsize=7.5, va="bottom", ha="right")
ax.plot([n_(r) for r in opt], [r["val_acc"] for r in opt], "o", color=C_PLS, ms=5.5, mec=SURF, mew=1.0, zorder=3)
bs, cur = [], -1
for r in opt:
    cur = max(cur, r["val_acc"])
    bs.append(cur)
ax.step([n_(r) for r in opt], bs, where="post", color=INK2, lw=1.4, zorder=2)
ax.set_xlabel(L("Tentativa Optuna", "Optuna trial"))
ax.set_ylabel(L("Akurasi validasi a 50 epoca (%)", "Validation accuracy at 50 epochs (%)"))
ax.set_title(L("(a) Historico da busca", "(a) Search history"), loc="left")
ax = axs[1]
style_ax(ax, True, True)
ax.set_xscale("log")
ax.plot([r["hp"]["lr"] for r in opt], [r["val_acc"] for r in opt], "o", color=C_PLS, ms=5.5, mec=SURF, mew=1.0)
ax.plot([base["hp"]["lr"]], [base["val_acc"]], "D", color=INK2, ms=6.5, mec=SURF, mew=1.0)
ax.set_xlabel(L("Taxa de aprendizado (log)", "Learning rate (log scale)"))
ax.set_title(L("(b) Validacao x taxa de aprendizado", "(b) Validation accuracy against learning rate"), loc="left")
if len(axs) == 3:
    ax = axs[2]
    style_ax(ax, True, False)
    for i, (rs, col, lab) in enumerate(((x2, INK2, L("R0", "R0")), (o2, C_PLS, L("Tersetel", "Tuned")))):
        a = [r["test_acc"] for r in sorted(rs, key=lambda r: r["seed"])]
        ax.plot([i] * len(a), a, "o", color=col, ms=6, mec=SURF, mew=1.0, zorder=3)
        ax.plot([i - 0.22, i + 0.22], [st.mean(a)] * 2, color=INK, lw=2.0, zorder=4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([L("R0", "R0"), L("Tersetel Optuna", "Optuna-tuned")])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(90.0, 92.0)   # eixo largo: a diferenca entre configuracoes e pequena frente ao ruido entre seeds; nao ampliar
    ax.set_ylabel(L("Akurasi uji a 200 epoca (%)", "Test accuracy at 200 epochs (%)"))
    ax.set_title(L("(c) Confirmacao, seeds novas 3 a 5", "(c) Confirmation, new seeds 3 to 5"), loc="left")
fig.tight_layout()
save(fig, "fig12_optuna")
