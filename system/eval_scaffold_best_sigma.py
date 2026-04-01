#!/usr/bin/env python
"""
Avaliação final do melhor sigma encontrado pelo AG para SCAFFOLD.
Roda treino FL completo com best_sigma e gera curva acurácia/round.
"""

import copy
import json
import os
import sys
import warnings
import numpy as np
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")

import logging
logging.getLogger().setLevel(logging.ERROR)

from flcore.servers.serverscaffold import SCAFFOLD
from flcore.clients.clientscaffold import clientSCAFFOLD
from flcore.trainmodel.models import FedAvgCNN
from utils.data_utils import read_client_data

# ── Carregar resultado da otimização ──────────────────────────────────────────
RESULT_JSON = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "results", "result_scafford",
    "Cifar10_SCAFFOLD_optimization_20260328_030915.json"
)

with open(RESULT_JSON) as f:
    opt_result = json.load(f)

best_sigma_per_client = [opt_result["sigma_per_client"][str(i)]
                          for i in range(opt_result["config"]["num_clients"])]
config = opt_result["config"]

print("=" * 60)
print("Avaliação final — SCAFFOLD com best_sigma do AG")
print("=" * 60)
print(f"Dataset      : {config['dataset']}")
print(f"Modelo       : {config['model']}")
print(f"Clientes     : {config['num_clients']}")
print(f"Rounds       : {config['global_rounds']}")
print(f"best_accuracy: {opt_result['best_accuracy']:.4f}")
print(f"best_epsilon : {opt_result['best_epsilon']:.4f}")
print(f"sigma range  : [{min(best_sigma_per_client):.2f}, {max(best_sigma_per_client):.2f}]")
print("=" * 60)


# ── Montar args ───────────────────────────────────────────────────────────────
class Args:
    pass

args = Args()
args.dataset          = config["dataset"]
args.num_clients      = config["num_clients"]
args.global_rounds    = config["global_rounds"]
args.local_epochs     = 1
args.local_learning_rate = 0.005
args.batch_size       = 32
args.join_ratio       = 1.0
args.random_join_ratio = False
args.num_classes      = 10
args.privacy          = True
args.dp_sigma         = 1.0          # sobrescrito por cliente abaixo
args.max_grad_norm    = 1.0
args.top_cnt          = 100
args.auto_break       = False
args.eval_gap         = 1
args.save_folder_name = "results"
args.algorithm        = "SCAFFOLD"
args.goal             = "optimization"
args.times            = 0
args.num_new_clients  = 0
args.fine_tuning_epoch_new = 0
args.dlg_eval            = False
args.dlg_gap             = 100
args.batch_num_per_client = 2
args.client_drop_rate = 0.0
args.train_slow_rate  = 0.0
args.send_slow_rate   = 0.0
args.time_select      = False
args.time_threthold   = 10000
args.server_learning_rate = 1.0
args.verbose                   = True
args.sigma_per_client          = best_sigma_per_client
args.learning_rate_decay       = False
args.learning_rate_decay_gamma = 0.99

# GPU
args.device    = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
args.device_id = "1"

# Modelo
args.model = FedAvgCNN(in_features=3, num_classes=10, dim=1600).to(args.device)

print(f"\nDevice: {args.device}")
print("Iniciando treino...\n")

# ── Criar servidor e aplicar sigmas ───────────────────────────────────────────
server = SCAFFOLD(args, times=0)

for client in server.clients:
    client.dp_sigma = best_sigma_per_client[client.id]
    print(f"  Cliente {client.id:2d}: σ = {client.dp_sigma:.4f}")

print()

# ── Treinar ───────────────────────────────────────────────────────────────────
server.train()

# ── Coletar curvas ────────────────────────────────────────────────────────────
acc_per_round     = server.rs_test_acc
loss_per_round    = server.rs_train_loss
epsilon_per_round = server.rs_epsilon

rounds = list(range(len(acc_per_round)))

# ── Salvar JSON com curvas ────────────────────────────────────────────────────
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "results", "result_scafford")
os.makedirs(out_dir, exist_ok=True)

curves = {
    "rounds":           rounds,
    "acc_per_round":    [float(x) for x in acc_per_round],
    "loss_per_round":   [float(x) for x in loss_per_round],
    "epsilon_per_round": [float(x) for x in epsilon_per_round],
    "best_sigma_per_client": best_sigma_per_client,
}
curves_path = os.path.join(out_dir, "SCAFFOLD_best_sigma_curves.json")
with open(curves_path, "w") as f:
    json.dump(curves, f, indent=2)
print(f"\nCurvas salvas em: {curves_path}")

# ── Gerar gráfico ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("SCAFFOLD — Best σ do AG | CIFAR-10 | 20 clientes | DP", fontsize=13)

# Acurácia
axes[0].plot(rounds, [a * 100 for a in acc_per_round], color="steelblue", lw=2)
axes[0].set_xlabel("Round")
axes[0].set_ylabel("Acurácia (%)")
axes[0].set_title(f"Acurácia por Round\n(max={max(acc_per_round)*100:.2f}%)")
axes[0].grid(True, alpha=0.3)

# Loss
axes[1].plot(rounds[:len(loss_per_round)], loss_per_round, color="coral", lw=2)
axes[1].set_xlabel("Round")
axes[1].set_ylabel("Loss")
axes[1].set_title("Train Loss por Round")
axes[1].grid(True, alpha=0.3)

# Epsilon
if epsilon_per_round:
    axes[2].plot(range(len(epsilon_per_round)), epsilon_per_round, color="seagreen", lw=2)
    axes[2].set_xlabel("Round")
    axes[2].set_ylabel("ε (epsilon)")
    axes[2].set_title(f"Budget de Privacidade\n(final ε={epsilon_per_round[-1]:.4f})")
    axes[2].grid(True, alpha=0.3)
else:
    axes[2].text(0.5, 0.5, "sem dados", ha="center", va="center")

plt.tight_layout()
plot_path = os.path.join(out_dir, "SCAFFOLD_best_sigma_acc_per_round.png")
plt.savefig(plot_path, dpi=150, bbox_inches="tight")
print(f"Gráfico salvo em: {plot_path}")
print("\nFinalizado.")
