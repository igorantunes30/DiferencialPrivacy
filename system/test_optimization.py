#!/usr/bin/env python
"""
Quick test script for sigma optimization module.
Runs a minimal optimization to verify everything works.

Usage:
    python test_optimization.py
"""

import os
import sys
import torch
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_client_grouper():
    """Test client grouping functionality."""
    print("\n[TEST] ClientGrouper")
    print("-" * 40)

    from optimization.client_groups import ClientGrouper

    # Simulate 20 clients with varying dataset sizes
    client_samples = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550,
                      600, 650, 700, 750, 800, 850, 900, 950, 1000, 1050]

    grouper = ClientGrouper(num_groups=3)
    grouper.fit(client_samples)

    print(grouper.summary())

    # Test sigma application
    sigma_vector = [0.5, 1.0, 1.5]  # low, mid, high
    sigma_per_client = grouper.apply_sigma_vector(sigma_vector, 20)

    print(f"\nSigma vector: {sigma_vector}")
    print(f"Sigma per client: {sigma_per_client[:5]}... (first 5)")

    assert len(sigma_per_client) == 20
    print("[PASS] ClientGrouper test passed")
    return True


def test_genetic_algorithm():
    """Test GA functionality with mock fitness."""
    print("\n[TEST] GeneticAlgorithm")
    print("-" * 40)

    from optimization.genetic_algorithm import GeneticAlgorithm

    # Mock fitness function
    def mock_fitness(sigma_vector):
        # Simple mock: higher sigma = lower accuracy but lower epsilon
        avg_sigma = np.mean(sigma_vector)
        acc = 0.9 - 0.1 * avg_sigma + np.random.normal(0, 0.01)
        eps = 10.0 / (avg_sigma + 0.1) + np.random.normal(0, 0.1)
        fitness = acc - 0.1 * eps
        return (fitness, acc, eps)

    ga = GeneticAlgorithm(
        num_genes=3,
        sigma_min=0.1,
        sigma_max=2.0,
        population_size=5,
        generations=3,
        seed=42
    )

    best = ga.evolve(mock_fitness, verbose=True)

    assert best is not None
    assert best.fitness is not None
    assert len(best.sigma_vector) == 3

    print(f"\nBest solution: {best}")
    print("[PASS] GeneticAlgorithm test passed")
    return True


def test_imports():
    """Test all module imports."""
    print("\n[TEST] Module imports")
    print("-" * 40)

    try:
        from optimization import GeneticAlgorithm, FitnessEvaluator, ClientGrouper
        print("  optimization module: OK")

        from flcore.servers.serveravg import FedAvg
        print("  FedAvg server: OK")

        from flcore.clients.clientavg import clientAVG
        print("  clientAVG: OK")

        from flcore.trainmodel.models import FedAvgCNN, DNN
        print("  models: OK")

        from utils.data_utils import read_client_data
        print("  data_utils: OK")

        print("[PASS] All imports successful")
        return True

    except ImportError as e:
        print(f"[FAIL] Import error: {e}")
        return False


def test_full_pipeline_mock():
    """Test full pipeline with mocked training."""
    print("\n[TEST] Full pipeline (mocked)")
    print("-" * 40)

    from optimization.genetic_algorithm import GeneticAlgorithm
    from optimization.client_groups import ClientGrouper

    # Setup
    client_samples = list(range(100, 2100, 100))  # 20 clients
    grouper = ClientGrouper(num_groups=3)
    grouper.fit(client_samples)

    print(grouper.summary())

    # Mock fitness that simulates FL training
    eval_count = [0]

    def mock_fl_fitness(sigma_vector):
        eval_count[0] += 1
        sigma_per_client = grouper.apply_sigma_vector(sigma_vector, 20)

        # Simulate: heterogeneous sigma can improve accuracy
        # if properly allocated (lower sigma for larger datasets)
        variance_penalty = np.std(sigma_vector) * 0.05

        avg_sigma = np.mean(sigma_per_client)
        acc = 0.85 - 0.05 * avg_sigma + variance_penalty + np.random.normal(0, 0.01)
        eps = 8.0 / (avg_sigma + 0.1) + np.random.normal(0, 0.1)

        # Bonus for proper allocation (low sigma for high data clients)
        if sigma_vector[2] < sigma_vector[0]:  # high group has lower sigma
            acc += 0.02

        fitness = acc - 0.1 * eps
        return (fitness, acc, eps)

    # Run GA
    ga = GeneticAlgorithm(
        num_genes=3,
        sigma_min=0.1,
        sigma_max=2.0,
        population_size=6,
        generations=4,
        seed=42
    )

    best = ga.evolve(mock_fl_fitness, verbose=True)

    print(f"\nTotal evaluations: {eval_count[0]}")
    print(f"Best sigma: {best.sigma_vector}")
    print(f"Best fitness: {best.fitness:.4f}")

    # Check if GA found that high-data clients should have lower sigma
    if best.sigma_vector[2] < best.sigma_vector[0]:
        print("[INSIGHT] GA discovered: larger datasets benefit from lower sigma")

    print("[PASS] Full pipeline test passed")
    return True


def main():
    print("=" * 50)
    print("SIGMA OPTIMIZATION MODULE TESTS")
    print("=" * 50)

    tests = [
        ("Imports", test_imports),
        ("ClientGrouper", test_client_grouper),
        ("GeneticAlgorithm", test_genetic_algorithm),
        ("Full Pipeline (Mock)", test_full_pipeline_mock),
    ]

    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"[ERROR] {name}: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))

    print("\n" + "=" * 50)
    print("TEST SUMMARY")
    print("=" * 50)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")

    all_passed = all(r[1] for r in results)
    print("\n" + ("All tests passed!" if all_passed else "Some tests failed!"))

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
