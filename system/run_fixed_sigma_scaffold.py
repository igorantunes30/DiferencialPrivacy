#!/usr/bin/env python
"""
Treino SCAFFOLD com sigma fixo (todos os clientes com mesmo sigma).
Roda 4 vezes: sigma in [1, 4, 12, 20].
Salva curvas acc/round, loss/round, epsilon/round para cada sigma.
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
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")

import logging
logging.getLogger().setLevel(logging.ERROR)

from flcore.servers.serverscaffold import SCAFFOLD
from flcore.clients.clientscaffold import clientSCAFFOLD
from flcore.trainmodel.models import FedAvgCNN

# ── Configuração ──────────────────────────────────────────────────────────────
SIGMA_LIST    = [1, 4, 12, 20]
NUM_CLIENTS   = 20
GLOBAL_ROUNDS = 50
DEVICE        = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

OUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "result_scafford", "fixed_sigma"
)
os.makedirs(OUT_DIR, exist_ok=True)


def build_args(sigma: float) -> object:
    class Args: pass
    args = Args()
    args.dataset                 = "Cifar10"
    args.num_clients             = NUM_CLIENTS
    args.global_rounds           = GLOBAL_ROUNDS
    args.local_epochs            = 1
    args.local_learning_rate     = 0.005
    args.batch_size              = 32
    args.join_ratio              = 1.0
    args.random_join_ratio       = False
    args.num_classes             = 10
    args.privacy                 = True
    args.dp_sigma                = sigma
    args.max_grad_norm           = 1.0
    args.top_cnt                 = 100
    args.auto_break              = False
    args.eval_gap                = 1
    args.save_folder_name        = "results"
    args.algorithm               = "SCAFFOLD"
    args.goal                    = f"fixed_sigma_{int(sigma)}"
    args.times                   = 0
    args.num_new_clients         = 0
    args.fine_tuning_epoch_new   = 0
    args.dlg_eval                = False
    args.dlg_gap                 = 100
    args.batch_num_per_client    = 2
    args.client_drop_rate        = 0.0
    args.train_slow_rate         = 0.0
    args.send_slow_rate          = 0.0
    args.time_select             = False
    args.time_threthold          = 10000
    args.server_learning_rate    = 1.0
    args.verbose                 = False
    args.learning_rate_decay     = False
    args.learning_rate_decay_gamma = 0.99
    args.sigma_per_client        = [sigma] * NUM_CLIENTS
    args.device                  = DEVICE
    args.device_id               = "1"
    args.model = FedAvgCNN(in_features=3, num_classes=10, dim=1600).to(DEVICE)
    return args


def run_one(sigma: float):
    print(f"\n{'='*60}")
    print(f"  SCAFFOLD — sigma fixo = {sigma} (todos os {NUM_CLIENTS} clientes)")
    print(f"{'='*60}")

    args = build_args(sigma)
    server = SCAFFOLD(args, times=0)

    # Aplica sigma fixo a todos os clientes
    for client in server.clients:
        client.dp_sigma = sigma

    server.train()

    acc  = server.rs_test_acc
    loss = server.rs_train_loss
    eps  = server.rs_epsilon

    best_acc = max(acc) if acc else 0.0
    final_eps = eps[-1] if eps else 0.0

    print(f"  -> Acurácia máxima: {best_acc*100:.2f}%  |  ε final: {final_eps:.4f}")

    # Salvar JSON
    curves = {
        "sigma":            sigma,
        "rounds":           list(range(len(acc))),
        "acc_per_round":    [float(x) for x in acc],
        "loss_per_round":   [float(x) for x in loss],
        "epsilon_per_round":[float(x) for x in eps],
        "best_accuracy":    float(best_acc),
        "final_epsilon":    float(final_eps),
    }
    json_path = os.path.join(OUT_DIR, f"SCAFFOLD_sigma{int(sigma)}_curves.json")
    with open(json_path, "w") as f:
        json.dump(curves, f, indent=2)
    print(f"  Salvo: {json_path}")

    del server
    torch.cuda.empty_cache()

    return curves


# ── Execução ──────────────────────────────────────────────────────────────────
all_results = {}
for sigma in SIGMA_LIST:
    all_results[sigma] = run_one(sigma)

# ── Gráfico comparativo ───────────────────────────────────────────────────────
print("\nGerando gráfico comparativo...")

colors = {1: "#e74c3c", 4: "#e67e22", 12: "#2980b9", 20: "#27ae60"}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle(
    "SCAFFOLD — Sigma Fixo por Valor | CIFAR-10 | 20 clientes | DP",
    fontsize=13
)

for sigma, curves in all_results.items():
    rounds = curves["rounds"]
    label  = f"σ={sigma}"
    color  = colors[sigma]

    axes[0].plot(rounds, [a*100 for a in curves["acc_per_round"]],
                 label=label, color=color, lw=2)
    axes[1].plot(rounds[:len(curves["loss_per_round"])], curves["loss_per_round"],
                 label=label, color=color, lw=2)
    if curves["epsilon_per_round"]:
        axes[2].plot(range(len(curves["epsilon_per_round"])), curves["epsilon_per_round"],
                     label=label, color=color, lw=2)

axes[0].set_xlabel("Round"); axes[0].set_ylabel("Acurácia (%)")
axes[0].set_title("Acurácia por Round"); axes[0].legend(); axes[0].grid(True, alpha=0.3)

axes[1].set_xlabel("Round"); axes[1].set_ylabel("Loss")
axes[1].set_title("Train Loss por Round"); axes[1].legend(); axes[1].grid(True, alpha=0.3)

axes[2].set_xlabel("Round"); axes[2].set_ylabel("ε (epsilon)")
axes[2].set_title("Budget de Privacidade"); axes[2].legend(); axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plot_path = os.path.join(OUT_DIR, "SCAFFOLD_fixed_sigma_comparison.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"Gráfico salvo: {plot_path}")

# ── Resumo final ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("RESUMO FINAL")
print("="*60)
print(f"{'Sigma':>6} | {'Acc máx':>10} | {'ε final':>10}")
print("-"*34)
for sigma, curves in all_results.items():
    print(f"  σ={sigma:>2}  | {curves['best_accuracy']*100:>9.2f}% | {curves['final_epsilon']:>10.4f}")
print("="*60)
print("\nTodos os resultados salvos em:", OUT_DIR)
