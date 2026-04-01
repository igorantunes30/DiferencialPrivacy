#!/usr/bin/env python
"""
Gráfico: Razão Acurácia/Orçamento vs Rodadas de Comunicação
"""

import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Configurações
SIGMA_VALUES = [1, 4, 12]
DATASET = 'Cifar10'
RESULTS_PATH = '../results/'
OUTPUT_PATH = './'

# Cores para cada sigma
COLORS = {
    1: '#1f77b4',    # Azul
    4: '#ff7f0e',    # Laranja
    12: '#2ca02c',   # Verde
    20: '#d62728',   # Vermelho
}

LINE_STYLES = {
    1: '-',
    4: '--',
    12: '-.',
    20: ':',
}

MARKERS = {
    1: 'o',
    4: 's',
    12: '^',
    20: 'D',
}


def load_data(algorithm, sigma):
    """Carrega dados de acurácia e epsilon."""
    # Arquivo de acurácia
    acc_file = f"{DATASET}_{algorithm}_sigma_{sigma}_0.h5"
    acc_path = os.path.join(RESULTS_PATH, acc_file)

    # Arquivo de epsilon
    eps_file = f"{DATASET}_{algorithm}_sigma{float(sigma)}_sigma_{sigma}_{0}_epsilon.h5"
    eps_path = os.path.join(RESULTS_PATH, eps_file)

    accuracy = None
    epsilon = None

    if os.path.exists(acc_path):
        with h5py.File(acc_path, 'r') as hf:
            accuracy = np.array(hf['rs_test_acc']) * 100

    if os.path.exists(eps_path):
        with h5py.File(eps_path, 'r') as hf:
            epsilon = np.array(hf['rs_epsilon'])

    return accuracy, epsilon


def plot_ratio_vs_rounds(algorithm='FedALA'):
    """Plota razão acurácia/epsilon vs rodadas."""
    plt.figure(figsize=(12, 8))

    data_found = False

    for sigma in SIGMA_VALUES:
        accuracy, epsilon = load_data(algorithm, sigma)

        if accuracy is not None and epsilon is not None:
            # Calcular razão (acurácia / epsilon)
            # Evitar divisão por zero
            epsilon_safe = np.where(epsilon > 0, epsilon, 1e-10)
            ratio = accuracy / epsilon_safe

            rounds = np.arange(1, len(ratio) + 1)

            data_found = True
            plt.plot(
                rounds, ratio,
                color=COLORS[sigma],
                linestyle=LINE_STYLES[sigma],
                linewidth=2.5,
                marker=MARKERS[sigma],
                markersize=6,
                markevery=2,
                label=f'σ = {sigma}'
            )

            print(f"{algorithm} σ={sigma}: razão final = {ratio[-1]:.2f} (acc={accuracy[-1]:.1f}%, ε={epsilon[-1]:.2f})")

    if not data_found:
        print(f"Nenhum dado encontrado para {algorithm}")
        return

    plt.xlabel('Rodadas de Comunicação', fontsize=14)
    plt.ylabel('Razão Acurácia/Orçamento (% / ε)', fontsize=14)
    plt.title(f'{algorithm} com DP - Eficiência de Privacidade\n(Acurácia / Epsilon) vs Rodadas - CIFAR-10', fontsize=16)
    plt.legend(loc='best', fontsize=12, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    output_file = os.path.join(OUTPUT_PATH, f'tradeoff_razao_{algorithm}.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nGráfico salvo em: {output_file}")

    plt.close()


def plot_ratio_comparison():
    """Compara razão entre FedALA e FedAvg."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    algorithms = ['FedALA', 'FedAvg']

    for idx, algorithm in enumerate(algorithms):
        ax = axes[idx]

        for sigma in SIGMA_VALUES:
            accuracy, epsilon = load_data(algorithm, sigma)

            if accuracy is not None and epsilon is not None:
                epsilon_safe = np.where(epsilon > 0, epsilon, 1e-10)
                ratio = accuracy / epsilon_safe
                rounds = np.arange(1, len(ratio) + 1)

                ax.plot(
                    rounds, ratio,
                    color=COLORS[sigma],
                    linestyle=LINE_STYLES[sigma],
                    linewidth=2.5,
                    marker=MARKERS[sigma],
                    markersize=6,
                    markevery=2,
                    label=f'σ = {sigma}'
                )

        ax.set_xlabel('Rodadas de Comunicação', fontsize=14)
        ax.set_ylabel('Acurácia / ε', fontsize=14)
        ax.set_title(f'{algorithm}', fontsize=14)
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle('Eficiência de Privacidade: Razão Acurácia/Orçamento vs Rodadas\n(CIFAR-10)',
                fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    output_file = os.path.join(OUTPUT_PATH, 'tradeoff_razao_comparacao.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Gráfico salvo em: {output_file}")

    plt.close()


def plot_single_ratio_graph():
    """Plota um único gráfico com todas as curvas de razão."""
    plt.figure(figsize=(12, 8))

    algorithms = ['FedALA', 'FedAvg']
    algo_line = {'FedALA': '-', 'FedAvg': '--'}

    for algorithm in algorithms:
        for sigma in SIGMA_VALUES:
            accuracy, epsilon = load_data(algorithm, sigma)

            if accuracy is not None and epsilon is not None:
                epsilon_safe = np.where(epsilon > 0, epsilon, 1e-10)
                ratio = accuracy / epsilon_safe
                rounds = np.arange(1, len(ratio) + 1)

                linestyle = algo_line[algorithm]
                alpha = 1.0 if algorithm == 'FedALA' else 0.7
                lw = 2.5 if algorithm == 'FedALA' else 2.0

                plt.plot(
                    rounds, ratio,
                    color=COLORS[sigma],
                    linestyle=linestyle,
                    linewidth=lw,
                    marker=MARKERS[sigma] if algorithm == 'FedALA' else None,
                    markersize=6,
                    markevery=2,
                    alpha=alpha,
                    label=f'{algorithm} σ={sigma}'
                )

    plt.xlabel('Rodadas de Comunicação', fontsize=14)
    plt.ylabel('Razão Acurácia/Orçamento (% / ε)', fontsize=14)
    plt.title('Eficiência de Privacidade: Acurácia/Epsilon vs Rodadas\n(CIFAR-10)', fontsize=16)
    plt.legend(loc='best', fontsize=10, ncol=2, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    output_file = os.path.join(OUTPUT_PATH, 'tradeoff_razao_acuracia_orcamento.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Gráfico salvo em: {output_file}")

    plt.close()


def main():
    print("=" * 60)
    print("GRÁFICO: RAZÃO ACURÁCIA/ORÇAMENTO vs RODADAS")
    print("=" * 60)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    print("\n--- FedALA ---")
    plot_ratio_vs_rounds('FedALA')

    print("\n--- FedAvg ---")
    plot_ratio_vs_rounds('FedAvg')

    print("\n--- Comparação ---")
    plot_ratio_comparison()

    print("\n--- Gráfico Único ---")
    plot_single_ratio_graph()

    print("\n" + "=" * 60)
    print("Concluído!")
    print("=" * 60)


if __name__ == "__main__":
    main()
