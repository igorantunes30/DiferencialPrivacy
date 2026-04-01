#!/usr/bin/env python
"""
FedAvg — sigma fixo [1, 4, 12, 20] + sigma adaptativo do AG.
Gera curvas acc/round, loss/round, epsilon/round e gráficos comparativos.
"""

import copy
import json
import os
import sys
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")

import logging
logging.getLogger().setLevel(logging.ERROR)

from flcore.servers.serveravg import FedAvg
from flcore.clients.clientavg import clientAVG
from flcore.trainmodel.models import FedAvgCNN

# ── Configuração ───────────────────────────────────────────────────────────────
SIGMA_LIST    = [1, 4, 12, 20]
NUM_CLIENTS   = 20
GLOBAL_ROUNDS = 50
DEVICE        = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

OPT_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "result_fedavg",
    "Cifar10_FedAvg_optimization_20260328_101729.json"
)

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "result_fedavg"
)
os.makedirs(OUT_DIR, exist_ok=True)

# ── Carregar best sigma do AG ──────────────────────────────────────────────────
with open(OPT_JSON) as f:
    opt_result = json.load(f)

best_sigma_per_client = [opt_result["sigma_per_client"][str(i)]
                          for i in range(NUM_CLIENTS)]
print("=" * 60)
print("Best sigma do AG (FedAvg):")
print(f"  sigma_mapping: {opt_result['sigma_mapping']}")
print(f"  best_accuracy: {opt_result['best_accuracy']*100:.2f}%")
print(f"  best_epsilon : {opt_result['best_epsilon']:.4f}")
print("=" * 60)


# ── Builder de args ────────────────────────────────────────────────────────────
def build_args(sigma_value: float, goal_tag: str, sigma_per_client: list = None):
    class Args: pass
    args = Args()
    args.dataset                  = "Cifar10"
    args.num_clients              = NUM_CLIENTS
    args.global_rounds            = GLOBAL_ROUNDS
    args.local_epochs             = 1
    args.local_learning_rate      = 0.005
    args.batch_size               = 32
    args.join_ratio               = 1.0
    args.random_join_ratio        = False
    args.num_classes              = 10
    args.privacy                  = True
    args.dp_sigma                 = sigma_value
    args.max_grad_norm            = 1.0
    args.top_cnt                  = 100
    args.auto_break               = False
    args.eval_gap                 = 1
    args.save_folder_name         = "results"
    args.algorithm                = "FedAvg"
    args.goal                     = goal_tag
    args.times                    = 0
    args.num_new_clients          = 0
    args.fine_tuning_epoch_new    = 0
    args.dlg_eval                 = False
    args.dlg_gap                  = 100
    args.batch_num_per_client     = 2
    args.client_drop_rate         = 0.0
    args.train_slow_rate          = 0.0
    args.send_slow_rate           = 0.0
    args.time_select              = False
    args.time_threthold           = 10000
    args.server_learning_rate     = 1.0
    args.verbose                  = False
    args.learning_rate_decay      = False
    args.learning_rate_decay_gamma = 0.99
    args.sigma_per_client         = sigma_per_client or [sigma_value] * NUM_CLIENTS
    args.device                   = DEVICE
    args.device_id                = "1"
    args.model = FedAvgCNN(in_features=3, num_classes=10, dim=1600).to(DEVICE)
    return args


# ── Função de treino ───────────────────────────────────────────────────────────
def run_one(label: str, sigma_display, args, sigma_per_client: list):
    print(f"\n{'='*60}")
    print(f"  FedAvg — {label}")
    print(f"{'='*60}")

    server = FedAvg(args, times=0)
    for client in server.clients:
        client.dp_sigma = sigma_per_client[client.id]

    server.train()

    acc  = server.rs_test_acc
    loss = server.rs_train_loss
    eps  = server.rs_epsilon

    best_acc  = max(acc) if acc else 0.0
    final_eps = eps[-1] if eps else 0.0
    print(f"  -> Acurácia máxima: {best_acc*100:.2f}%  |  ε final: {final_eps:.4f}")

    curves = {
        "label":             label,
        "sigma":             sigma_display,
        "rounds":            list(range(len(acc))),
        "acc_per_round":     [float(x) for x in acc],
        "loss_per_round":    [float(x) for x in loss],
        "epsilon_per_round": [float(x) for x in eps],
        "best_accuracy":     float(best_acc),
        "final_epsilon":     float(final_eps),
    }

    fname = label.replace(" ", "_").replace("=", "").replace("/", "")
    json_path = os.path.join(OUT_DIR, f"FedAvg_{fname}_curves.json")
    with open(json_path, "w") as f:
        json.dump(curves, f, indent=2)
    print(f"  Salvo: {json_path}")

    del server
    torch.cuda.empty_cache()
    return curves


# ── Execução ───────────────────────────────────────────────────────────────────
all_results = {}

# Sigma fixo
for s in SIGMA_LIST:
    args = build_args(s, f"fixed_sigma_{s}")
    all_results[f"fixo_{s}"] = run_one(
        f"sigma fixo={s}", s, args, [s] * NUM_CLIENTS
    )

# Sigma adaptativo (AG)
args_adap = build_args(
    float(best_sigma_per_client[0]),
    "adaptive_AG",
    sigma_per_client=best_sigma_per_client
)
all_results["adaptativo"] = run_one(
    "sigma adaptativo AG",
    opt_result["sigma_mapping"],
    args_adap,
    best_sigma_per_client
)


# ── Gráfico 1: Fixo vs Adaptativo (acc, loss, ε por round) ────────────────────
print("\nGerando gráficos...")

fixed_colors = {1: "#e74c3c", 4: "#e67e22", 12: "#2980b9", 20: "#27ae60"}

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.suptitle(
    "FedAvg — Sigma Fixo vs Sigma Adaptativo (AG) | CIFAR-10 | 20 clientes | DP",
    fontsize=13, fontweight="bold"
)

for s in SIGMA_LIST:
    d = all_results[f"fixo_{s}"]
    kw = dict(color=fixed_colors[s], lw=1.8, ls="--",
              label=f"σ fixo={s}  (acc={d['best_accuracy']*100:.1f}%, ε={d['final_epsilon']:.2f})")
    axes[0].plot(d["rounds"], [a*100 for a in d["acc_per_round"]], **kw)
    axes[1].plot(d["rounds"][:len(d["loss_per_round"])], d["loss_per_round"], **kw)
    if d["epsilon_per_round"]:
        axes[2].plot(range(len(d["epsilon_per_round"])), d["epsilon_per_round"], **kw)

d_a = all_results["adaptativo"]
kw_a = dict(color="#8e44ad", lw=2.5, ls="-",
            label=f"σ adaptativo AG  (acc={d_a['best_accuracy']*100:.1f}%, ε={d_a['final_epsilon']:.2f})")
axes[0].plot(d_a["rounds"], [a*100 for a in d_a["acc_per_round"]], **kw_a)
axes[1].plot(d_a["rounds"][:len(d_a["loss_per_round"])], d_a["loss_per_round"], **kw_a)
if d_a["epsilon_per_round"]:
    axes[2].plot(range(len(d_a["epsilon_per_round"])), d_a["epsilon_per_round"], **kw_a)

for ax, title, ylabel in zip(
    axes,
    ["Acurácia por Round", "Train Loss por Round", "Budget de Privacidade (ε)"],
    ["Acurácia (%)", "Loss", "ε (epsilon)"]
):
    ax.set_xlabel("Round"); ax.set_ylabel(ylabel)
    ax.set_title(title); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

plt.tight_layout()
p = os.path.join(OUT_DIR, "FedAvg_fixo_vs_adaptativo.png")
plt.savefig(p, dpi=150, bbox_inches="tight")
print(f"Salvo: {p}")


# ── Gráfico 2: Trade-off Acurácia × ε ─────────────────────────────────────────
fig2, axes2 = plt.subplots(1, 2, figsize=(15, 6))
fig2.suptitle(
    "FedAvg — Trade-off Acurácia × Privacidade (ε) | CIFAR-10 | 20 clientes",
    fontsize=13, fontweight="bold"
)

ax, ax2 = axes2

for s in SIGMA_LIST:
    d = all_results[f"fixo_{s}"]
    acc = np.array(d["acc_per_round"]) * 100
    eps = np.array(d["epsilon_per_round"])
    n   = min(len(acc), len(eps))
    c   = fixed_colors[s]
    ax.scatter(eps[:n], acc[:n], color=c, s=18, alpha=0.5, zorder=2)
    ax.plot(eps[:n], acc[:n], color=c, lw=1.8, ls="--", alpha=0.8,
            label=f"σ fixo={s}  (acc={d['best_accuracy']*100:.1f}%, ε={d['final_epsilon']:.2f})")
    ax.annotate(f"R{n}", (eps[n-1], acc[n-1]),
                textcoords="offset points", xytext=(5,3), fontsize=7, color=c)
    ratio = acc[:n] / (eps[:n] + 1e-6)
    ax2.plot(range(n), ratio, color=c, lw=1.8, ls="--", label=f"σ fixo={s}", alpha=0.85)

acc_a = np.array(d_a["acc_per_round"]) * 100
eps_a = np.array(d_a["epsilon_per_round"])
n_a   = min(len(acc_a), len(eps_a))
ax.scatter(eps_a[:n_a], acc_a[:n_a], color="#8e44ad", s=28, alpha=0.7, zorder=4, marker="*")
ax.plot(eps_a[:n_a], acc_a[:n_a], color="#8e44ad", lw=2.5, ls="-",
        label=f"σ adaptativo AG  (acc={d_a['best_accuracy']*100:.1f}%, ε={d_a['final_epsilon']:.2f})")
ax.annotate(f"R{n_a}", (eps_a[n_a-1], acc_a[n_a-1]),
            textcoords="offset points", xytext=(5,3), fontsize=7,
            color="#8e44ad", fontweight="bold")
ratio_a = acc_a[:n_a] / (eps_a[:n_a] + 1e-6)
ax2.plot(range(n_a), ratio_a, color="#8e44ad", lw=2.5, ls="-",
         label="σ adaptativo AG", alpha=0.95)

ax.set_xlabel("ε (budget acumulado)", fontsize=11)
ax.set_ylabel("Acurácia (%)", fontsize=11)
ax.set_title("Trade-off Acurácia × ε\n(cada ponto = 1 round)", fontsize=11)
ax.legend(fontsize=8, loc="lower right"); ax.grid(True, alpha=0.3)

ax2.set_xlabel("Round", fontsize=11)
ax2.set_ylabel("Acurácia / ε  (eficiência de privacidade)", fontsize=11)
ax2.set_title("Eficiência de Privacidade por Round\n(Acc/ε — quanto maior, melhor)", fontsize=11)
ax2.legend(fontsize=8); ax2.grid(True, alpha=0.3)

plt.tight_layout()
p2 = os.path.join(OUT_DIR, "FedAvg_acc_epsilon_tradeoff.png")
plt.savefig(p2, dpi=150, bbox_inches="tight")
print(f"Salvo: {p2}")


# ── Resumo ─────────────────────────────────────────────────────────────────────
print("\n" + "="*62)
print(f"{'Configuração':<22} | {'Acc máx':>9} | {'ε final':>9} | {'Acc/ε final':>11}")
print("-"*62)
for s in SIGMA_LIST:
    d = all_results[f"fixo_{s}"]
    acc = np.array(d["acc_per_round"]) * 100
    eps = np.array(d["epsilon_per_round"])
    n   = min(len(acc), len(eps))
    r   = (acc[:n] / (eps[:n] + 1e-6))[-1]
    print(f"  σ fixo = {s:<12} | {d['best_accuracy']*100:>8.2f}% | {d['final_epsilon']:>9.4f} | {r:>11.2f}")
print(f"  σ adaptativo AG   | {d_a['best_accuracy']*100:>8.2f}% | {d_a['final_epsilon']:>9.4f} | {ratio_a[-1]:>11.2f}")
print("="*62)
print("\nTodos os resultados em:", OUT_DIR)
