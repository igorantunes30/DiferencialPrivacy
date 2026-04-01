#!/usr/bin/env python
"""
Gráfico de trade-off Acurácia × Epsilon por round.
Cada ponto = 1 round. Eixo X = ε acumulado, Eixo Y = acurácia.
Mostra quanto budget de privacidade foi gasto para cada nível de acurácia.
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D

BASE      = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "results", "result_scafford")
FIXED_DIR = os.path.join(BASE, "fixed_sigma")
OUT_DIR   = FIXED_DIR

# ── Carregar dados ─────────────────────────────────────────────────────────────
fixed_sigmas = [1, 4, 12, 20]
fixed_styles = {
    1:  dict(color="#e74c3c", ls="--", lw=1.8, marker="o", ms=4),
    4:  dict(color="#e67e22", ls="--", lw=1.8, marker="s", ms=4),
    12: dict(color="#2980b9", ls="--", lw=1.8, marker="^", ms=4),
    20: dict(color="#27ae60", ls="--", lw=1.8, marker="D", ms=4),
}
fixed_data = {}
for s in fixed_sigmas:
    with open(os.path.join(FIXED_DIR, f"SCAFFOLD_sigma{s}_curves.json")) as f:
        fixed_data[s] = json.load(f)

with open(os.path.join(BASE, "SCAFFOLD_best_sigma_curves.json")) as f:
    adaptive = json.load(f)

# ── Figura com 2 subplots ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle(
    "SCAFFOLD — Trade-off Acurácia × Privacidade (ε) | CIFAR-10 | 20 clientes",
    fontsize=13, fontweight="bold"
)

# ── Subplot 1: Acurácia × ε (curva de trade-off, cada ponto = 1 round) ────────
ax = axes[0]

for s, d in fixed_data.items():
    acc = np.array(d["acc_per_round"]) * 100
    eps = np.array(d["epsilon_per_round"])
    n   = min(len(acc), len(eps))
    st  = fixed_styles[s]
    sc  = ax.scatter(eps[:n], acc[:n], color=st["color"], s=18,
                     alpha=0.5, zorder=2)
    ax.plot(eps[:n], acc[:n], color=st["color"], lw=st["lw"],
            ls=st["ls"], alpha=0.8, zorder=1)
    # Marcar round final
    ax.annotate(f"R{n}", (eps[n-1], acc[n-1]),
                textcoords="offset points", xytext=(5, 3),
                fontsize=7, color=st["color"])

# Adaptativo
acc_a = np.array(adaptive["acc_per_round"]) * 100
eps_a = np.array(adaptive["epsilon_per_round"])
n_a   = min(len(acc_a), len(eps_a))
ax.scatter(eps_a[:n_a], acc_a[:n_a], color="#8e44ad", s=28,
           alpha=0.7, zorder=4, marker="*")
ax.plot(eps_a[:n_a], acc_a[:n_a], color="#8e44ad", lw=2.5,
        ls="-", alpha=0.9, zorder=3)
ax.annotate(f"R{n_a}", (eps_a[n_a-1], acc_a[n_a-1]),
            textcoords="offset points", xytext=(5, 3),
            fontsize=7, color="#8e44ad", fontweight="bold")

ax.set_xlabel("ε (budget de privacidade acumulado)", fontsize=11)
ax.set_ylabel("Acurácia (%)", fontsize=11)
ax.set_title("Trade-off Acurácia × ε\n(cada ponto = 1 round)", fontsize=11)
ax.grid(True, alpha=0.3)

# Legenda
legend_elements = [
    Line2D([0],[0], color=fixed_styles[s]["color"], lw=1.8, ls="--",
           marker="o", ms=5,
           label=f"σ fixo={s}  (max acc={fixed_data[s]['best_accuracy']*100:.1f}%, ε={fixed_data[s]['final_epsilon']:.2f})")
    for s in fixed_sigmas
] + [
    Line2D([0],[0], color="#8e44ad", lw=2.5, ls="-", marker="*", ms=8,
           label=f"σ adaptativo AG  (max acc={max(acc_a):.1f}%, ε={eps_a[n_a-1]:.2f})")
]
ax.legend(handles=legend_elements, fontsize=8, loc="lower right")

# ── Subplot 2: Acurácia/ε (ratio) por round — eficiência de privacidade ───────
ax2 = axes[1]

for s, d in fixed_data.items():
    acc = np.array(d["acc_per_round"]) * 100
    eps = np.array(d["epsilon_per_round"])
    n   = min(len(acc), len(eps))
    ratio = acc[:n] / (eps[:n] + 1e-6)
    st    = fixed_styles[s]
    ax2.plot(range(n), ratio, color=st["color"], lw=st["lw"],
             ls=st["ls"], label=f"σ fixo={s}", alpha=0.85)

ratio_a = acc_a[:n_a] / (eps_a[:n_a] + 1e-6)
ax2.plot(range(n_a), ratio_a, color="#8e44ad", lw=2.5, ls="-",
         label="σ adaptativo AG", alpha=0.95)

ax2.set_xlabel("Round", fontsize=11)
ax2.set_ylabel("Acurácia / ε  (eficiência de privacidade)", fontsize=11)
ax2.set_title("Eficiência de Privacidade por Round\n(Acc/ε — quanto maior, melhor)", fontsize=11)
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
out = os.path.join(OUT_DIR, "SCAFFOLD_acc_epsilon_tradeoff.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Gráfico salvo: {out}")

# ── Resumo de eficiência ───────────────────────────────────────────────────────
print("\n" + "="*62)
print(f"{'Configuração':<22} | {'Acc/ε máx':>10} | {'Acc/ε final':>12}")
print("-"*62)
for s, d in fixed_data.items():
    acc = np.array(d["acc_per_round"]) * 100
    eps = np.array(d["epsilon_per_round"])
    n   = min(len(acc), len(eps))
    ratio = acc[:n] / (eps[:n] + 1e-6)
    print(f"  σ fixo = {s:<12} | {ratio.max():>10.2f} | {ratio[-1]:>12.2f}")
print(f"  σ adaptativo AG   | {ratio_a.max():>10.2f} | {ratio_a[-1]:>12.2f}")
print("="*62)
