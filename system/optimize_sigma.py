#!/usr/bin/env python
"""
Sigma Optimization for Federated Learning with Differential Privacy

This script optimizes the noise allocation (σ) per client group using
a Genetic Algorithm, following the specification in:
- roteiro_optimazation.md
- arq_AG.md

Usage:
    python optimize_sigma.py [options]

Example:
    python optimize_sigma.py -data mnist -m cnn -nc 20 -gr 20 --population 10 --generations 10
"""

import copy
import torch
import argparse
import os
import sys
import time
import warnings
import numpy as np
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flcore.servers.serveravg import FedAvg
from flcore.clients.clientavg import clientAVG
from flcore.servers.serverscaffold import SCAFFOLD
from flcore.clients.clientscaffold import clientSCAFFOLD
from flcore.trainmodel.models import *
from utils.data_utils import read_client_data

from optimization.genetic_algorithm import GeneticAlgorithm
from optimization.fitness import FitnessEvaluator
from optimization.client_groups import ClientGrouper

import logging
logger = logging.getLogger()
logger.setLevel(logging.ERROR)
warnings.simplefilter("ignore")


def get_model(args):
    """Create model based on args."""
    model_str = args.model

    if model_str == "cnn":
        if "mnist" in args.dataset.lower():
            return FedAvgCNN(in_features=1, num_classes=args.num_classes, dim=1024).to(args.device)
        elif "cifar10" in args.dataset.lower():
            return FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=1600).to(args.device)
        else:
            return FedAvgCNN(in_features=3, num_classes=args.num_classes, dim=10816).to(args.device)

    elif model_str == "dnn":
        if "mnist" in args.dataset.lower():
            return DNN(1*28*28, 100, num_classes=args.num_classes).to(args.device)
        elif "cifar10" in args.dataset.lower():
            return DNN(3*32*32, 100, num_classes=args.num_classes).to(args.device)
        else:
            return DNN(60, 20, num_classes=args.num_classes).to(args.device)

    elif model_str == "mlr":
        if "mnist" in args.dataset.lower():
            return Mclr_Logistic(1*28*28, num_classes=args.num_classes).to(args.device)
        elif "cifar10" in args.dataset.lower():
            return Mclr_Logistic(3*32*32, num_classes=args.num_classes).to(args.device)
        else:
            return Mclr_Logistic(60, num_classes=args.num_classes).to(args.device)

    else:
        raise NotImplementedError(f"Model {model_str} not supported for optimization")


def get_client_samples(args):
    """Get training sample counts per client."""
    samples = []
    for i in range(args.num_clients):
        train_data = read_client_data(args.dataset, i, is_train=True)
        samples.append(len(train_data))
    return samples


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy types and non-serializable objects."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return str(obj)


def save_results(args, best_individual, ga, output_dir, client_grouper=None):
    """Save optimization results."""
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"{args.dataset}_{args.algorithm}_optimization_{timestamp}"

    # Build sigma_mapping and client_groups if grouper is available
    sigma_mapping = None
    client_groups_data = None
    if client_grouper is not None:
        sigma_vec = best_individual.sigma_vector
        group_sigmas = {}
        for group in client_grouper.group_names:
            indices = client_grouper.get_group_clients(group)
            if indices:
                group_sigmas[group] = float(np.mean([sigma_vec[i] for i in indices]))
        sigma_mapping = group_sigmas
        client_groups_data = {g: client_grouper.get_group_clients(g) for g in client_grouper.group_names}

    # Save best sigma configuration
    result = {
        'best_sigma': best_individual.sigma_vector,
        'best_accuracy': best_individual.accuracy,
        'best_epsilon': best_individual.epsilon,
        'best_fitness': best_individual.fitness,
        'sigma_per_client': {str(i): v for i, v in enumerate(best_individual.sigma_vector)},
        'sigma_mapping': sigma_mapping,
        'client_groups': client_groups_data,
        'convergence': ga.get_convergence_data(),
        'config': {
            'dataset': args.dataset,
            'model': args.model.__class__.__name__ if not isinstance(args.model, str) else args.model,
            'num_clients': args.num_clients,
            'global_rounds': args.global_rounds,
            'population_size': args.population,
            'generations': args.ga_generations,
            'sigma_min': args.sigma_min,
            'sigma_max': args.sigma_max,
            'lambda_weight': args.lambda_weight,
            'fitness_type': args.fitness_type
        }
    }

    # Save JSON
    json_path = os.path.join(output_dir, f"{base_name}.json")
    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2, cls=_NumpyEncoder)
    print(f"Results saved to: {json_path}")

    # Save convergence plot
    try:
        import matplotlib.pyplot as plt

        conv_data = ga.get_convergence_data()
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Fitness
        ax = axes[0, 0]
        ax.plot(conv_data['generations'], conv_data['best_fitness'], 'b-o', label='Best')
        ax.plot(conv_data['generations'], conv_data['avg_fitness'], 'r--', label='Average')
        ax.set_xlabel('Generation')
        ax.set_ylabel('Fitness')
        ax.set_title('Fitness Convergence')
        ax.legend()
        ax.grid(True)

        # Accuracy
        ax = axes[0, 1]
        ax.plot(conv_data['generations'], conv_data['best_accuracy'], 'g-o', label='Best')
        ax.plot(conv_data['generations'], conv_data['avg_accuracy'], 'r--', label='Average')
        ax.set_xlabel('Generation')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy Convergence')
        ax.legend()
        ax.grid(True)

        # Epsilon
        ax = axes[1, 0]
        ax.plot(conv_data['generations'], conv_data['best_epsilon'], 'm-o', label='Best')
        ax.plot(conv_data['generations'], conv_data['avg_epsilon'], 'r--', label='Average')
        ax.set_xlabel('Generation')
        ax.set_ylabel('Epsilon (ε)')
        ax.set_title('Privacy Budget Convergence')
        ax.legend()
        ax.grid(True)

        # Best sigma per generation (show min/mean/max across clients)
        ax = axes[1, 1]
        history = ga.history
        sigma_min_vals = [min(h['best_sigma']) for h in history]
        sigma_mean_vals = [np.mean(h['best_sigma']) for h in history]
        sigma_max_vals = [max(h['best_sigma']) for h in history]
        ax.plot(conv_data['generations'], sigma_min_vals, 'b-o', label='σ_min')
        ax.plot(conv_data['generations'], sigma_mean_vals, 'g-s', label='σ_mean')
        ax.plot(conv_data['generations'], sigma_max_vals, 'r-^', label='σ_max')
        ax.fill_between(conv_data['generations'], sigma_min_vals, sigma_max_vals, alpha=0.2)
        ax.set_xlabel('Generation')
        ax.set_ylabel('Sigma (σ)')
        ax.set_title('Best Sigma Values per Generation (per-client)')
        ax.legend()
        ax.grid(True)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, f"{base_name}_convergence.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Convergence plot saved to: {plot_path}")

    except ImportError:
        print("matplotlib not available, skipping plot")

    return json_path


CAMPAIGN_START_FILE = "/tmp/fl_campaign_start.json"


def run_optimization(args):
    """Run the sigma optimization."""
    # Write campaign start marker for dashboard filtering
    with open(CAMPAIGN_START_FILE, "w") as _f:
        json.dump({"started": datetime.now().isoformat()}, _f)

    # Write current config for dashboard (pop_size, etc.)
    with open("/tmp/fl_opt_config.json", "w") as _f:
        json.dump({
            "population_size": args.population,
            "ga_generations": args.ga_generations,
            "sigma_min": args.sigma_min,
            "sigma_max": args.sigma_max,
            "lambda_weight": args.lambda_weight,
            "fitness_type": args.fitness_type,
            "global_rounds": args.global_rounds,
            "mutation_rate": args.mutation_rate,
            "mutation_sigma": args.mutation_sigma,
        }, _f)

    print("=" * 70)
    print("SIGMA OPTIMIZATION FOR FEDERATED LEARNING WITH DP")
    print("=" * 70)
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model}")
    print(f"Clients: {args.num_clients}")
    print(f"Global rounds: {args.global_rounds}")
    print(f"Population: {args.population}")
    print(f"Generations: {args.ga_generations}")
    print(f"Sigma range: [{args.sigma_min}, {args.sigma_max}]")
    print(f"Fitness type: {args.fitness_type}")
    print(f"Lambda weight: {args.lambda_weight}")
    print(f"Device(s): {args.device_ids}")
    print("=" * 70)

    # Setup device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
        args.device_ids = [0]

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.device_ids))

    # Create model
    args.model = get_model(args)
    print(f"\nModel architecture:\n{args.model}")

    # Get client sample counts
    print("\nAnalyzing client data distribution...")
    client_samples = get_client_samples(args)
    print(f"Client samples: min={min(client_samples)}, max={max(client_samples)}, "
          f"mean={np.mean(client_samples):.1f}")

    # Per-client sigma: one sigma value per client
    num_genes = args.num_clients
    print(f"\nOptimizing sigma per-client: {num_genes} independent sigma values")
    for i, s in enumerate(client_samples):
        print(f"  Client {i}: {s} samples")

    # Select server/client class based on algorithm
    algo_map = {
        "FedAvg":  (FedAvg,   clientAVG),
        "SCAFFOLD": (SCAFFOLD, clientSCAFFOLD),
    }
    if args.algorithm not in algo_map:
        raise ValueError(f"Algorithm '{args.algorithm}' not supported. Choose: {list(algo_map.keys())}")
    server_class, client_class = algo_map[args.algorithm]
    print(f"\nAlgorithm: {args.algorithm} (server={server_class.__name__}, client={client_class.__name__})")

    # Create fitness evaluator
    print("Initializing fitness evaluator...")
    fitness_evaluator = FitnessEvaluator(
        args=args,
        server_class=server_class,
        client_class=client_class,
        fitness_type=args.fitness_type,
        lambda_weight=args.lambda_weight,
        use_cache=True,
        device_ids=args.device_ids
    )

    # Dummy grouper (not used for per-client mode)
    client_grouper = ClientGrouper(num_groups=3)
    client_grouper.fit(client_samples)

    # Create fitness function wrappers (sigma_vector already has one value per client)
    def fitness_func(sigma_vector):
        return fitness_evaluator.evaluate(
            sigma_vector, client_grouper, verbose=args.verbose
        )

    def parallel_fitness_func(sigma_vectors):
        return fitness_evaluator.evaluate_parallel(
            sigma_vectors, client_grouper, verbose=args.verbose
        )

    # Create GA
    _csv_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", "csv"))
    ga = GeneticAlgorithm(
        num_genes=num_genes,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        population_size=args.population,
        generations=args.ga_generations,
        mutation_rate=args.mutation_rate,
        mutation_sigma=args.mutation_sigma,
        crossover_rate=args.crossover_rate,
        elitism=args.elitism,
        tournament_size=args.tournament_size,
        seed=args.seed,
        csv_dir=_csv_dir,
    )

    # Run optimization
    use_parallel = len(args.device_ids) > 1
    print(f"\nStarting optimization ({'parallel on GPUs ' + str(args.device_ids) if use_parallel else 'sequential'})...")
    start_time = time.time()

    best_individual = ga.evolve(
        fitness_func=fitness_func,
        parallel_fitness_func=parallel_fitness_func if use_parallel else None,
        verbose=True
    )

    total_time = time.time() - start_time

    # Print final results
    print("\n" + "=" * 70)
    print("OPTIMIZATION RESULTS")
    print("=" * 70)
    print(f"Best sigma configuration (per-client):")
    for i, s in enumerate(best_individual.sigma_vector):
        print(f"  Client {i:2d}: σ = {s:.4f}")
    print(f"\nPerformance:")
    print(f"  Accuracy: {best_individual.accuracy:.4f}")
    print(f"  Epsilon:  {best_individual.epsilon:.4f}")
    print(f"  Fitness:  {best_individual.fitness:.4f}")
    print(f"\nTotal evaluations: {fitness_evaluator.evaluation_count}")
    print(f"Total time: {total_time / 60:.2f} minutes")
    print("=" * 70)

    # Save results
    output_dir = os.path.join(os.path.dirname(__file__), "..", "results", "optimization")
    save_results(args, best_individual, ga, output_dir, client_grouper)

    # Print comparison with baseline
    print("\n" + "=" * 70)
    print("COMPARISON WITH BASELINE")
    print("=" * 70)
    print(f"Baseline: σ = {args.sigma_max} for all clients")
    print("\nRunning baseline evaluation...")

    baseline_sigma = [args.sigma_max] * args.num_clients
    baseline_fitness, baseline_acc, baseline_eps = fitness_func(baseline_sigma)

    print(f"\nBaseline results:")
    print(f"  Accuracy: {baseline_acc:.4f}")
    print(f"  Epsilon:  {baseline_eps:.4f}")
    print(f"  Fitness:  {baseline_fitness:.4f}")

    print(f"\nOptimized vs Baseline:")
    acc_diff = best_individual.accuracy - baseline_acc
    eps_diff = best_individual.epsilon - baseline_eps
    print(f"  Accuracy: {'+' if acc_diff >= 0 else ''}{acc_diff:.4f} ({'+' if acc_diff >= 0 else ''}{acc_diff/baseline_acc*100:.2f}%)")
    print(f"  Epsilon:  {'+' if eps_diff >= 0 else ''}{eps_diff:.4f} ({'+' if eps_diff >= 0 else ''}{eps_diff/baseline_eps*100:.2f}%)")
    print("=" * 70)

    return best_individual, ga


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sigma Optimization for FL with DP")

    # Dataset and model
    parser.add_argument('-data', "--dataset", type=str, default="Cifar10")
    parser.add_argument('-nb', "--num_classes", type=int, default=10)  # Cifar10 = 10 classes
    parser.add_argument('-m', "--model", type=str, default="cnn")

    # FL parameters
    parser.add_argument('-nc', "--num_clients", type=int, default=20)
    parser.add_argument('-gr', "--global_rounds", type=int, default=50)
    parser.add_argument('-ls', "--local_epochs", type=int, default=1)
    parser.add_argument('-lbs', "--batch_size", type=int, default=32)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.005)
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0)
    parser.add_argument('-algo', "--algorithm", type=str, default="FedAvg")
    parser.add_argument('-slr', "--server_learning_rate", type=float, default=1.0)

    # FedALA-specific parameters
    parser.add_argument('-et', "--eta", type=float, default=1.0,
                        help="ALA step size")
    parser.add_argument('-s', "--rand_percent", type=int, default=80,
                        help="Percentage of random selected neurons for ALA")
    parser.add_argument('-p', "--layer_idx", type=int, default=2,
                        help="Layer index for ALA aggregation")

    # GA parameters
    parser.add_argument('--population', type=int, default=10,
                        help="Population size for GA")
    parser.add_argument('--ga_generations', type=int, default=10,
                        help="Number of generations")
    parser.add_argument('--sigma_min', type=float, default=1.0,
                        help="Minimum sigma value")
    parser.add_argument('--sigma_max', type=float, default=20.0,
                        help="Maximum sigma value (baseline)")
    parser.add_argument('--mutation_rate', type=float, default=0.2,
                        help="Mutation probability per gene")
    parser.add_argument('--mutation_sigma', type=float, default=1.0,
                        help="Standard deviation for Gaussian mutation")
    parser.add_argument('--crossover_rate', type=float, default=0.8,
                        help="Crossover probability")
    parser.add_argument('--elitism', type=int, default=2,
                        help="Number of elite individuals")
    parser.add_argument('--tournament_size', type=int, default=3,
                        help="Tournament selection size")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed")

    # Fitness parameters
    parser.add_argument('--fitness_type', type=str, default='linear',
                        choices=['linear', 'ratio'],
                        help="Fitness function type")
    parser.add_argument('--lambda_weight', type=float, default=0.1,
                        help="Weight for epsilon in linear fitness")

    # Device
    parser.add_argument('-dev', "--device", type=str, default="cuda")
    parser.add_argument('-did', "--device_ids", type=int, nargs='+', default=[0, 1],
                        help="GPU device IDs")

    # Other
    parser.add_argument('-v', "--verbose", action='store_true',
                        help="Verbose output")
    parser.add_argument('-sfn', "--save_folder_name", type=str, default='items')

    # Additional args needed by FL system
    parser.add_argument('-ld', "--learning_rate_decay", type=bool, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-rjr', "--random_join_ratio", type=bool, default=False)
    parser.add_argument('-pv', "--prev", type=int, default=0)
    parser.add_argument('-t', "--times", type=int, default=1)
    parser.add_argument('-eg', "--eval_gap", type=int, default=1)
    parser.add_argument('-dp', "--privacy", type=bool, default=True)
    parser.add_argument('-dps', "--dp_sigma", type=float, default=1.0)
    parser.add_argument('-ab', "--auto_break", type=bool, default=False)
    parser.add_argument('-dlg', "--dlg_eval", type=bool, default=False)
    parser.add_argument('-dlgg', "--dlg_gap", type=int, default=100)
    parser.add_argument('-bnpc', "--batch_num_per_client", type=int, default=2)
    parser.add_argument('-nnc', "--num_new_clients", type=int, default=0)
    parser.add_argument('-ften', "--fine_tuning_epoch_new", type=int, default=0)
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0)
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0)
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0)
    parser.add_argument('-ts', "--time_select", type=bool, default=False)
    parser.add_argument('-tth', "--time_threthold", type=float, default=10000)
    parser.add_argument('-tb', "--tensorboard", type=bool, default=False)
    parser.add_argument("--goal", type=str, default="optimization")

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_optimization(args)
