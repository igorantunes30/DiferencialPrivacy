#!/usr/bin/env python
"""
Script para gerar grafico de desempenho FedALA com diferentes valores de sigma.
"""

import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Configuracoes
SIGMA_VALUES = [1, 4, 12, 20]
DATASET = 'Cifar10'
ALGORITHM = 'FedALA'
RESULTS_PATH = '../results/'
OUTPUT_PATH = '../graficos/'

# Cores para cada sigma
COLORS = {
    'sem_dp': '#1f77b4',  # Azul
    1: '#ff7f0e',         # Laranja
    4: '#2ca02c',         # Verde
    12: '#d62728',        # Vermelho
    20: '#9467bd',        # Roxo
}

# Marcadores
MARKERS = {
    'sem_dp': 'o',
    1: 's',
    4: '^',
    12: 'd',
    20: 'p',
}

def load_accuracy_data(sigma=None, goal=None, times=0):
    """Carrega os dados de acuracia de um arquivo h5."""
    if sigma is None:
        # Sem DP
        filename = f"{DATASET}_{ALGORITHM}_sem_dp_{times}.h5"
    else:
        if goal is None:
            goal = f'sigma_{sigma}'
        filename = f"{DATASET}_{ALGORITHM}_{goal}_{times}.h5"

    filepath = os.path.join(RESULTS_PATH, filename)

    if not os.path.exists(filepath):
        print(f"Arquivo nao encontrado: {filepath}")
        return None

    try:
        with h5py.File(filepath, 'r') as hf:
            accuracy = np.array(hf['rs_test_acc'])
            print(f"Sigma={sigma}: {len(accuracy)} rodadas carregadas, melhor acc: {np.max(accuracy):.4f}")
            return accuracy
    except Exception as e:
        print(f"Erro ao carregar {filepath}: {e}")
        return None

def plot_fedala_performance():
    """Plota o grafico de desempenho FedALA."""
    plt.figure(figsize=(12, 8))

    # Carregar dados sem DP (se existir)
    acc_sem_dp = load_accuracy_data(sigma=None)
    if acc_sem_dp is not None:
        rounds = np.arange(len(acc_sem_dp))
        plt.plot(
            rounds, acc_sem_dp,
            color=COLORS['sem_dp'],
            linestyle='-',
            linewidth=2,
            marker=MARKERS['sem_dp'],
            markersize=6,
            label='FedALA (Sem DP)'
        )

    # Carregar dados com diferentes sigmas
    for sigma in SIGMA_VALUES:
        accuracy = load_accuracy_data(sigma=sigma)

        if accuracy is not None:
            rounds = np.arange(len(accuracy))
            plt.plot(
                rounds, accuracy,
                color=COLORS[sigma],
                linestyle='--',
                linewidth=2,
                marker=MARKERS[sigma],
                markersize=6,
                label=f'FedALA (DP $\\sigma$ = {sigma})'
            )

    plt.xlabel('Global Communication Round', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    plt.title('Desempenho: FedALA (Com e Sem DP)', fontsize=16)
    plt.legend(loc='lower right', fontsize=11, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.tight_layout()

    # Criar pasta de saida se nao existir
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Salvar o grafico
    output_file = os.path.join(OUTPUT_PATH, 'grafico_FedALA.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"\nGrafico salvo em: {output_file}")

    plt.show()

def main():
    print("="*60)
    print("GERACAO DO GRAFICO DE DESEMPENHO FEDALA")
    print("="*60)

    plot_fedala_performance()

if __name__ == "__main__":
    main()
