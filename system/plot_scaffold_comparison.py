#!/usr/bin/env python
"""
Gráfico comparativo: sigma fixo [1, 4, 12, 20] + sigma adaptativo (AG).
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "results", "result_scafford")

FIXED_DIR = os.path.join(BASE, "fixed_sigma")

# ── Carregar dados ────────────────────────────────────────────────────────────
fixed_sigmas = [1, 4, 12, 20]
fixed_colors = {1: "#e74c3c", 4: "#e67e22", 12: "#2980b9", 20: "#27ae60"}
fixed_data = {}
for s in fixed_sigmas:
    with open(os.path.join(FIXED_DIR, f"SCAFFOLD_sigma{s}_curves.json")) as f:
        fixed_data[s] = json.load(f)

with open(os.path.join(BASE, "SCAFFOLD_best_sigma_curves.json")) as f:
    adaptive = json.load(f)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle(
    "SCAFFOLD — Sigma Fixo vs Sigma Adaptativo (AG) | CIFAR-10 | 20 clientes | DP",
    fontsize=13
)

for s, d in fixed_data.items():
    rounds = d["rounds"]
    kw = dict(color=fixed_colors[s], lw=1.8, linestyle="--", label=f"σ fixo={s}  (acc={d['best_accuracy']*100:.1f}%, ε={d['final_epsilon']:.2f})")
    axes[0].plot(rounds, [a*100 for a in d["acc_per_round"]], **kw)
    axes[1].plot(rounds[:len(d["loss_per_round"])], d["loss_per_round"], **kw)
    if d["epsilon_per_round"]:
        axes[2].plot(range(len(d["epsilon_per_round"])), d["epsilon_per_round"], **kw)

# Adaptativo
best_acc_adap = max(adaptive["acc_per_round"])
final_eps_adap = adaptive["epsilon_per_round"][-1]
kw_adap = dict(color="#8e44ad", lw=2.5, linestyle="-",
               label=f"σ adaptativo (AG)  (acc={best_acc_adap*100:.1f}%, ε={final_eps_adap:.2f})")
rounds_adap = adaptive["rounds"]
axes[0].plot(rounds_adap, [a*100 for a in adaptive["acc_per_round"]], **kw_adap)
axes[1].plot(rounds_adap[:len(adaptive["loss_per_round"])], adaptive["loss_per_round"], **kw_adap)
if adaptive["epsilon_per_round"]:
    axes[2].plot(range(len(adaptive["epsilon_per_round"])), adaptive["epsilon_per_round"], **kw_adap)

for ax, title, ylabel in zip(
    axes,
    ["Acurácia por Round", "Train Loss por Round", "Budget de Privacidade (ε)"],
    ["Acurácia (%)", "Loss", "ε (epsilon)"]
):
    ax.set_xlabel("Round")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=7.5)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
out = os.path.join(FIXED_DIR, "SCAFFOLD_fixo_vs_adaptativo.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print(f"Gráfico salvo: {out}")

# Resumo
print("\n" + "="*58)
print(f"{'Configuração':<25} | {'Acc máx':>9} | {'ε final':>9}")
print("-"*58)
for s, d in fixed_data.items():
    print(f"  σ fixo = {s:<15} | {d['best_accuracy']*100:>8.2f}% | {d['final_epsilon']:>9.4f}")
print(f"  σ adaptativo (AG)   | {best_acc_adap*100:>8.2f}% | {final_eps_adap:>9.4f}")
print("="*58)
