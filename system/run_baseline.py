#!/usr/bin/env python
"""
Run FedAvg baseline with fixed uniform sigma for fair comparison with AG.
Saves results in the same h5 format as the main training script.
"""

import copy
import torch
import argparse
import os
import sys
import warnings
import numpy as np
import h5py
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flcore.servers.serveravg import FedAvg
from flcore.clients.clientavg import clientAVG
from flcore.trainmodel.models import *

logger = logging.getLogger()
logger.setLevel(logging.ERROR)
warnings.simplefilter("ignore")


def get_model(args):
    if args.model == "cnn":
        if "mnist" in args.dataset.lower():
            return FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=1024).to(args.device)
        elif "cifar10" in args.dataset.lower():
            return FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
    elif args.model == "dnn":
        if "mnist" in args.dataset.lower():
            return DNN(1*28*28, 100, num_classes=args.num_classes).to(args.device)
        elif "cifar10" in args.dataset.lower():
            return DNN(3*32*32, 100, num_classes=args.num_classes).to(args.device)
    raise NotImplementedError(f"Model {args.model} / dataset {args.dataset} not supported")


def run_baseline(args):
    print("=" * 60)
    print(f"BASELINE: σ={args.dp_sigma}, {args.global_rounds} rounds, {args.num_clients} clients")
    print("=" * 60)

    args.model = get_model(args)

    server = FedAvg(args, times=0)

    # Set uniform sigma for all clients
    for client in server.clients:
        client.dp_sigma = args.dp_sigma

    server.train()

    best_acc = max(server.rs_test_acc) if server.rs_test_acc else 0.0
    final_eps = server.rs_epsilon[-1] if server.rs_epsilon else 0.0
    print(f"\nBest accuracy: {best_acc:.4f}")
    print(f"Final epsilon: {final_eps:.4f}")

    # Save results in h5 format (same as serverbase)
    result_path = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(result_path, exist_ok=True)

    algo = f"{args.dataset}_{args.algorithm}_{args.goal}_0"
    file_path = os.path.join(result_path, f"{algo}.h5")
    with h5py.File(file_path, 'w') as hf:
        hf.create_dataset('rs_test_acc',  data=server.rs_test_acc)
        hf.create_dataset('rs_train_loss', data=server.rs_train_loss if hasattr(server, 'rs_train_loss') else [])
    print(f"Accuracy saved: {file_path}")

    # Save epsilon
    eps_path = os.path.join(result_path, f"{args.dataset}_{args.algorithm}_sigma{args.dp_sigma}_{args.goal}_0_epsilon.h5")
    with h5py.File(eps_path, 'w') as hf:
        hf.create_dataset('rs_epsilon', data=server.rs_epsilon)
        hf.create_dataset('dp_sigma',   data=args.dp_sigma)
        hf.create_dataset('rounds',     data=list(range(len(server.rs_epsilon))))
    print(f"Epsilon saved:  {eps_path}")

    return best_acc, final_eps


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-data', "--dataset",              type=str,   default="Cifar10")
    parser.add_argument('-nb',   "--num_classes",          type=int,   default=10)
    parser.add_argument('-m',    "--model",                type=str,   default="cnn")
    parser.add_argument('-nc',   "--num_clients",          type=int,   default=20)
    parser.add_argument('-gr',   "--global_rounds",        type=int,   default=30)
    parser.add_argument('-ls',   "--local_epochs",         type=int,   default=1)
    parser.add_argument('-lbs',  "--batch_size",           type=int,   default=32)
    parser.add_argument('-lr',   "--local_learning_rate",  type=float, default=0.005)
    parser.add_argument('-jr',   "--join_ratio",           type=float, default=1.0)
    parser.add_argument('-algo', "--algorithm",            type=str,   default="FedAvg")
    parser.add_argument('-go',   "--goal",                 type=str,   default="baseline_30r")
    parser.add_argument('-dps',  "--dp_sigma",             type=float, default=1.0)
    parser.add_argument('-dev',  "--device",               type=str,   default="cuda")
    parser.add_argument('-did',  "--device_id",            type=str,   default="0")
    parser.add_argument('-seed', "--seed",                 type=int,   default=42)
    # Required by FL internals
    parser.add_argument('-dp',   "--privacy",              type=bool,  default=True)
    parser.add_argument('-slr',  "--server_learning_rate", type=float, default=1.0)
    parser.add_argument('-ld',   "--learning_rate_decay",  type=bool,  default=False)
    parser.add_argument('-ldg',  "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-rjr',  "--random_join_ratio",    type=bool,  default=False)
    parser.add_argument('-pv',   "--prev",                 type=int,   default=0)
    parser.add_argument('-t',    "--times",                type=int,   default=1)
    parser.add_argument('-eg',   "--eval_gap",             type=int,   default=1)
    parser.add_argument('-ab',   "--auto_break",           type=bool,  default=False)
    parser.add_argument('-dlg',  "--dlg_eval",             type=bool,  default=False)
    parser.add_argument('-dlgg', "--dlg_gap",              type=int,   default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int,   default=2)
    parser.add_argument('-nnc',  "--num_new_clients",      type=int,   default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new",type=int,   default=0)
    parser.add_argument('-cdr',  "--client_drop_rate",     type=float, default=0.0)
    parser.add_argument('-tsr',  "--train_slow_rate",      type=float, default=0.0)
    parser.add_argument('-ssr',  "--send_slow_rate",       type=float, default=0.0)
    parser.add_argument('-ts',   "--time_select",          type=bool,  default=False)
    parser.add_argument('-tth',  "--time_threthold",       type=float, default=10000)
    parser.add_argument('-tb',   "--tensorboard",          type=bool,  default=False)
    parser.add_argument('-sfn',  "--save_folder_name",     type=str,   default="items")
    parser.add_argument('-et',   "--eta",                  type=float, default=1.0)
    parser.add_argument('-s',    "--rand_percent",         type=int,   default=80)
    parser.add_argument('-p',    "--layer_idx",            type=int,   default=2)

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_baseline(args)
