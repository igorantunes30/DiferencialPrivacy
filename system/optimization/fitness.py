# Fitness evaluation for sigma optimization
# f(σ) = Acc - λ·ε  or  f(σ) = Acc / (ε + 1e-6)

import copy
import torch
import numpy as np
from typing import Tuple, List, Dict, Optional, Callable
import hashlib
import json


def _mp_evaluate_worker(task):
    """
    Worker function for multiprocessing-based parallel GPU evaluation.

    Must be defined at module level (not as a closure) so it can be pickled
    by the 'spawn' start method. Each call runs in its own process with an
    independent CUDA context, eliminating the deadlocks caused by sharing a
    CUDA context across threads.
    """
    import sys
    import os
    # Make sure the project directory is importable in the child process.
    _project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if _project_dir not in sys.path:
        sys.path.insert(0, _project_dir)

    import copy as _copy
    import torch as _torch

    (idx, sigma_vector, device_id, args, server_class, client_class,
     fitness_type, lambda_weight, client_groups, verbose) = task

    # Each subprocess gets its own copy and CUDA context.
    args = _copy.deepcopy(args)
    args.device = f"cuda:{device_id}"
    args.device_id = str(device_id)
    args.model = args.model.to(args.device)

    evaluator = FitnessEvaluator(
        args, server_class, client_class,
        fitness_type, lambda_weight, use_cache=False
    )
    result = evaluator.evaluate(sigma_vector, client_groups, verbose)
    return idx, result


class FitnessEvaluator:
    """
    Evaluates fitness of a sigma configuration by running FL training.

    Fitness functions:
    - 'linear': f(σ) = Acc - λ·ε
    - 'ratio': f(σ) = Acc / (ε + 1e-6)
    """

    def __init__(
        self,
        args,
        server_class,
        client_class,
        fitness_type: str = 'linear',
        lambda_weight: float = 0.1,
        use_cache: bool = True,
        device_ids: List[int] = None
    ):
        """
        Args:
            args: Training arguments
            server_class: Server class (e.g., FedAvg)
            client_class: Client class (e.g., clientAVG)
            fitness_type: 'linear' or 'ratio'
            lambda_weight: Weight for epsilon in linear fitness
            use_cache: Whether to cache fitness evaluations
            device_ids: List of GPU device IDs for parallel evaluation
        """
        self.args = args
        self.server_class = server_class
        self.client_class = client_class
        self.fitness_type = fitness_type
        self.lambda_weight = lambda_weight
        self.use_cache = use_cache
        self.cache: Dict[str, Tuple[float, float, float]] = {}
        self.device_ids = device_ids or [0]
        self.evaluation_count = 0

    def _sigma_to_key(self, sigma_vector: List[float]) -> str:
        """Convert sigma vector to cache key."""
        # Round to 4 decimal places for cache stability
        rounded = [round(s, 4) for s in sigma_vector]
        return hashlib.md5(json.dumps(rounded).encode()).hexdigest()

    def evaluate(
        self,
        sigma_vector: List[float],
        client_groups: 'ClientGrouper',
        verbose: bool = False
    ) -> Tuple[float, float, float]:
        """
        Evaluate fitness for a sigma configuration.

        Args:
            sigma_vector: [sigma_low, sigma_mid, sigma_high]
            client_groups: ClientGrouper instance
            verbose: Print progress

        Returns:
            (fitness, accuracy, epsilon)
        """
        # Check cache
        cache_key = self._sigma_to_key(sigma_vector)
        if self.use_cache and cache_key in self.cache:
            if verbose:
                print(f"  [Cache hit] σ={sigma_vector}")
            return self.cache[cache_key]

        self.evaluation_count += 1
        if verbose:
            print(f"  [Eval #{self.evaluation_count}] σ={sigma_vector}")

        # Create a copy of args with modified settings
        args_copy = copy.deepcopy(self.args)
        args_copy.privacy = True

        # Map sigma vector to per-client sigma
        # If sigma_vector already has one value per client, use directly
        if len(sigma_vector) == args_copy.num_clients:
            sigma_per_client = list(sigma_vector)
        else:
            sigma_per_client = client_groups.apply_sigma_vector(
                sigma_vector, args_copy.num_clients
            )

        # Store sigma per client in args for server to use
        args_copy.sigma_per_client = sigma_per_client

        # Run training
        acc, epsilon = self._run_training(args_copy, sigma_per_client, verbose)

        # Calculate fitness
        if self.fitness_type == 'linear':
            fitness = acc - self.lambda_weight * epsilon
        elif self.fitness_type == 'ratio':
            fitness = acc / (epsilon + 1e-6)
        else:
            raise ValueError(f"Unknown fitness type: {self.fitness_type}")

        result = (fitness, acc, epsilon)

        # Cache result
        if self.use_cache:
            self.cache[cache_key] = result

        if verbose:
            print(f"    -> Acc={acc:.4f}, ε={epsilon:.4f}, Fitness={fitness:.4f}")

        return result

    def _run_training(
        self,
        args,
        sigma_per_client: List[float],
        verbose: bool
    ) -> Tuple[float, float]:
        """
        Run FL training with given sigma configuration.

        Returns:
            (best_accuracy, final_epsilon)
        """
        # Reinitialize model
        model_copy = copy.deepcopy(self.args.model)
        model_copy = model_copy.to(args.device)
        args.model = model_copy

        # Create server
        server = self.server_class(args, times=0)

        # Apply per-client sigma
        for client in server.clients:
            client.dp_sigma = sigma_per_client[client.id]

        # Suppress output during training
        import sys
        import io
        if not verbose:
            old_stdout = sys.stdout
            sys.stdout = io.StringIO()

        try:
            # Run training
            server.train()

            # Get results
            best_acc = max(server.rs_test_acc) if server.rs_test_acc else 0.0
            final_epsilon = server.rs_epsilon[-1] if server.rs_epsilon else 0.0

        finally:
            if not verbose:
                sys.stdout = old_stdout

        # Cleanup
        del server
        torch.cuda.empty_cache()

        return best_acc, final_epsilon

    def evaluate_parallel(
        self,
        sigma_vectors: List[List[float]],
        client_groups: 'ClientGrouper',
        verbose: bool = False
    ) -> List[Tuple[float, float, float]]:
        """
        Evaluate multiple sigma configurations in parallel using multiple GPUs.

        Uses multiprocessing with the 'spawn' start method so that each worker
        gets an independent CUDA context.  ThreadPoolExecutor was replaced
        because threads share the same CUDA context and deadlock when two
        threads perform simultaneous CUDA operations.

        Args:
            sigma_vectors: List of sigma vectors to evaluate
            client_groups: ClientGrouper instance
            verbose: Print progress

        Returns:
            List of (fitness, accuracy, epsilon) tuples
        """
        import multiprocessing as mp

        results = [None] * len(sigma_vectors)

        # Check cache first and filter out cached results
        to_evaluate = []
        for idx, sigma_vector in enumerate(sigma_vectors):
            cache_key = self._sigma_to_key(sigma_vector)
            if self.use_cache and cache_key in self.cache:
                results[idx] = self.cache[cache_key]
            else:
                to_evaluate.append((idx, sigma_vector))

        if not to_evaluate:
            return results

        # Move model to CPU so it can be pickled by the spawn'd processes.
        args_cpu = copy.deepcopy(self.args)
        args_cpu.model = args_cpu.model.cpu()

        # Assign GPUs round-robin across tasks.
        tasks = [
            (idx, sigma_vector,
             self.device_ids[i % len(self.device_ids)],
             args_cpu, self.server_class, self.client_class,
             self.fitness_type, self.lambda_weight,
             client_groups, verbose)
            for i, (idx, sigma_vector) in enumerate(to_evaluate)
        ]

        ctx = mp.get_context('spawn')
        with ctx.Pool(processes=len(self.device_ids)) as pool:
            worker_results = pool.map(_mp_evaluate_worker, tasks)

        for idx, result in worker_results:
            results[idx] = result
            if self.use_cache:
                cache_key = self._sigma_to_key(sigma_vectors[idx])
                self.cache[cache_key] = result

        return results

    def clear_cache(self):
        """Clear the fitness cache."""
        self.cache.clear()

    def get_stats(self) -> Dict:
        """Get evaluation statistics."""
        return {
            'total_evaluations': self.evaluation_count,
            'cache_size': len(self.cache),
            'cache_hit_rate': (
                len(self.cache) / self.evaluation_count
                if self.evaluation_count > 0 else 0
            )
        }
