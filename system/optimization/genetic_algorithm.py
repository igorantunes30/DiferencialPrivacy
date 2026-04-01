# Genetic Algorithm for sigma optimization
# Based on arq_AG.md specification

import numpy as np
from typing import List, Tuple, Optional, Callable
import copy
import time
import os
import sys
# csv_logger is in system/utils — add system/ to path if needed
_system_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _system_dir not in sys.path:
    sys.path.insert(0, _system_dir)
from utils.csv_logger import log_opt_individual, log_opt_generation, CSV_DIR


class Individual:
    """Represents a candidate solution (chromosome)."""

    def __init__(self, sigma_vector: List[float]):
        self.sigma_vector = sigma_vector
        self.fitness: Optional[float] = None
        self.accuracy: Optional[float] = None
        self.epsilon: Optional[float] = None

    def __repr__(self):
        return f"Individual(σ={self.sigma_vector}, fitness={self.fitness:.4f})" if self.fitness else f"Individual(σ={self.sigma_vector})"

    def copy(self) -> 'Individual':
        ind = Individual(self.sigma_vector.copy())
        ind.fitness = self.fitness
        ind.accuracy = self.accuracy
        ind.epsilon = self.epsilon
        return ind


class GeneticAlgorithm:
    """
    Genetic Algorithm for optimizing sigma allocation.

    Chromosome: σ = [σ_low, σ_mid, σ_high]

    Parameters from arq_AG.md:
    - population_size: 5-10
    - generations: 5-10
    - mutation_rate: 0.1
    - crossover_rate: 0.8
    - elitism: 1-2
    """

    def __init__(
        self,
        num_genes: int = 3,
        sigma_min: float = 0.1,
        sigma_max: float = 2.0,
        population_size: int = 10,
        generations: int = 10,
        mutation_rate: float = 0.2,
        mutation_sigma: float = 0.1,
        crossover_rate: float = 0.8,
        elitism: int = 2,
        tournament_size: int = 3,
        seed: Optional[int] = None,
        csv_dir: Optional[str] = None,
    ):
        """
        Args:
            num_genes: Number of sigma values (groups)
            sigma_min: Minimum sigma value
            sigma_max: Maximum sigma value (baseline)
            population_size: Number of individuals
            generations: Number of generations
            mutation_rate: Probability of mutation per gene
            mutation_sigma: Standard deviation for Gaussian mutation
            crossover_rate: Probability of crossover
            elitism: Number of best individuals to keep
            tournament_size: Size for tournament selection
            seed: Random seed for reproducibility
        """
        self.num_genes = num_genes
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.mutation_sigma = mutation_sigma
        self.crossover_rate = crossover_rate
        self.elitism = elitism
        self.tournament_size = tournament_size

        if seed is not None:
            np.random.seed(seed)

        self.csv_dir = csv_dir or CSV_DIR
        self.population: List[Individual] = []
        self.best_individual: Optional[Individual] = None
        self.history: List[dict] = []

    def initialize_population(self) -> None:
        """Initialize population with random individuals."""
        self.population = []
        for _ in range(self.population_size):
            sigma_vector = np.random.uniform(
                self.sigma_min, self.sigma_max, self.num_genes
            ).tolist()
            self.population.append(Individual(sigma_vector))

        # Add baseline individual (all sigma_max)
        baseline = Individual([self.sigma_max] * self.num_genes)
        self.population[0] = baseline

    def evaluate_population(
        self,
        fitness_func: Callable[[List[float]], Tuple[float, float, float]],
        parallel: bool = False
    ) -> None:
        """
        Evaluate fitness for all individuals.

        Args:
            fitness_func: Function that takes sigma_vector and returns (fitness, acc, epsilon)
            parallel: Whether to use parallel evaluation
        """
        # Filter individuals without fitness
        to_evaluate = [ind for ind in self.population if ind.fitness is None]

        if not to_evaluate:
            return

        if parallel:
            # Get sigma vectors for parallel evaluation
            sigma_vectors = [ind.sigma_vector for ind in to_evaluate]
            results = fitness_func(sigma_vectors)

            for ind, (fitness, acc, epsilon) in zip(to_evaluate, results):
                ind.fitness = fitness
                ind.accuracy = acc
                ind.epsilon = epsilon
        else:
            for ind in to_evaluate:
                fitness, acc, epsilon = fitness_func(ind.sigma_vector)
                ind.fitness = fitness
                ind.accuracy = acc
                ind.epsilon = epsilon

    def tournament_selection(self) -> Individual:
        """Select an individual using tournament selection."""
        tournament = np.random.choice(
            self.population, self.tournament_size, replace=False
        )
        winner = max(tournament, key=lambda x: x.fitness)
        return winner.copy()

    def uniform_crossover(
        self,
        parent1: Individual,
        parent2: Individual
    ) -> Tuple[Individual, Individual]:
        """Apply uniform crossover to two parents."""
        if np.random.random() > self.crossover_rate:
            return parent1.copy(), parent2.copy()

        child1_sigma = []
        child2_sigma = []

        for i in range(self.num_genes):
            if np.random.random() < 0.5:
                child1_sigma.append(parent1.sigma_vector[i])
                child2_sigma.append(parent2.sigma_vector[i])
            else:
                child1_sigma.append(parent2.sigma_vector[i])
                child2_sigma.append(parent1.sigma_vector[i])

        return Individual(child1_sigma), Individual(child2_sigma)

    def mutate(self, individual: Individual) -> Individual:
        """Apply Gaussian mutation."""
        mutated_sigma = []
        for sigma in individual.sigma_vector:
            if np.random.random() < self.mutation_rate:
                # Gaussian mutation
                new_sigma = sigma + np.random.normal(0, self.mutation_sigma)
                # Clip to valid range
                new_sigma = np.clip(new_sigma, self.sigma_min, self.sigma_max)
                mutated_sigma.append(new_sigma)
            else:
                mutated_sigma.append(sigma)

        return Individual(mutated_sigma)

    def get_elite(self) -> List[Individual]:
        """Get the best individuals for elitism."""
        sorted_pop = sorted(
            self.population, key=lambda x: x.fitness, reverse=True
        )
        return [ind.copy() for ind in sorted_pop[:self.elitism]]

    def evolve(
        self,
        fitness_func: Callable[[List[float]], Tuple[float, float, float]],
        parallel_fitness_func: Optional[Callable] = None,
        verbose: bool = True,
        callback: Optional[Callable] = None
    ) -> Individual:
        """
        Run the genetic algorithm.

        Args:
            fitness_func: Function to evaluate single individual
            parallel_fitness_func: Optional function for parallel evaluation
            verbose: Print progress
            callback: Optional callback after each generation

        Returns:
            Best individual found
        """
        start_time = time.time()

        # Initialize
        if verbose:
            print("=" * 60)
            print("GENETIC ALGORITHM - Sigma Optimization")
            print("=" * 60)
            print(f"Population: {self.population_size}")
            print(f"Generations: {self.generations}")
            print(f"Sigma range: [{self.sigma_min}, {self.sigma_max}]")
            print(f"Genes: {self.num_genes}")
            print("=" * 60)

        self.initialize_population()

        for gen in range(self.generations):
            gen_start = time.time()

            if verbose:
                print(f"\n--- Generation {gen + 1}/{self.generations} ---")

            # Evaluate population
            if parallel_fitness_func is not None:
                self.evaluate_population(parallel_fitness_func, parallel=True)
            else:
                self.evaluate_population(fitness_func, parallel=False)

            # Update best
            current_best = max(self.population, key=lambda x: x.fitness)
            if self.best_individual is None or current_best.fitness > self.best_individual.fitness:
                self.best_individual = current_best.copy()

            # Record history
            fitnesses = [ind.fitness for ind in self.population]
            accuracies = [ind.accuracy for ind in self.population]
            epsilons = [ind.epsilon for ind in self.population]

            gen_record = {
                'generation': gen + 1,
                'best_fitness': current_best.fitness,
                'best_sigma': current_best.sigma_vector.copy(),
                'best_accuracy': current_best.accuracy,
                'best_epsilon': current_best.epsilon,
                'avg_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
                'avg_accuracy': np.mean(accuracies),
                'avg_epsilon': np.mean(epsilons),
                'time': time.time() - gen_start
            }
            self.history.append(gen_record)

            if verbose:
                print(f"  Best: σ={current_best.sigma_vector}")
                print(f"        Acc={current_best.accuracy:.4f}, ε={current_best.epsilon:.4f}")
                print(f"        Fitness={current_best.fitness:.4f}")
                print(f"  Avg Fitness: {gen_record['avg_fitness']:.4f} ± {gen_record['std_fitness']:.4f}")
                print(f"  Time: {gen_record['time']:.1f}s")

            # ── CSV: indivíduos desta geração ─────────────────────────────────
            for idx, ind in enumerate(self.population):
                if ind.fitness is not None:
                    log_opt_individual(
                        generation        = gen + 1,
                        total_generations = self.generations,
                        individual_idx    = idx,
                        run_id            = getattr(ind, "_run_id", ""),
                        fitness           = ind.fitness,
                        accuracy          = ind.accuracy,
                        epsilon           = ind.epsilon,
                        sigma_vector      = ind.sigma_vector,
                        csv_dir           = self.csv_dir,
                    )

            # ── CSV: resumo da geração ────────────────────────────────────────
            log_opt_generation(
                generation        = gen + 1,
                total_generations = self.generations,
                best_fitness      = gen_record["best_fitness"],
                best_accuracy     = gen_record["best_accuracy"],
                best_epsilon      = gen_record["best_epsilon"],
                avg_fitness       = gen_record["avg_fitness"],
                avg_accuracy      = gen_record["avg_accuracy"],
                avg_epsilon       = gen_record["avg_epsilon"],
                best_sigma        = current_best.sigma_vector,
                csv_dir           = self.csv_dir,
            )

            # Callback
            if callback:
                callback(gen, gen_record)

            # Skip evolution on last generation
            if gen == self.generations - 1:
                break

            # Elitism
            elite = self.get_elite()

            # Create new population
            new_population = elite.copy()

            # Fill rest with offspring
            while len(new_population) < self.population_size:
                # Selection
                parent1 = self.tournament_selection()
                parent2 = self.tournament_selection()

                # Crossover
                child1, child2 = self.uniform_crossover(parent1, parent2)

                # Mutation
                child1 = self.mutate(child1)
                child2 = self.mutate(child2)

                new_population.append(child1)
                if len(new_population) < self.population_size:
                    new_population.append(child2)

            self.population = new_population

        total_time = time.time() - start_time

        if verbose:
            print("\n" + "=" * 60)
            print("OPTIMIZATION COMPLETE")
            print("=" * 60)
            print(f"Best solution: σ = {self.best_individual.sigma_vector}")
            print(f"Best accuracy: {self.best_individual.accuracy:.4f}")
            print(f"Best epsilon: {self.best_individual.epsilon:.4f}")
            print(f"Best fitness: {self.best_individual.fitness:.4f}")
            print(f"Total time: {total_time / 60:.2f} minutes")
            print("=" * 60)

        return self.best_individual

    def get_convergence_data(self) -> dict:
        """Get convergence data for plotting."""
        return {
            'generations': [h['generation'] for h in self.history],
            'best_fitness': [h['best_fitness'] for h in self.history],
            'avg_fitness': [h['avg_fitness'] for h in self.history],
            'best_accuracy': [h['best_accuracy'] for h in self.history],
            'best_epsilon': [h['best_epsilon'] for h in self.history],
            'avg_accuracy': [h['avg_accuracy'] for h in self.history],
            'avg_epsilon': [h['avg_epsilon'] for h in self.history]
        }
