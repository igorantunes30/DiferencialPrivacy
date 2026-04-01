#!/usr/bin/env python
"""
Script para plotar o grafico de orcamento de privacidade (epsilon) vs rodadas
para diferentes valores de sigma usando FedALA.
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
    1: '#e41a1c',    # Vermelho
    4: '#377eb8',    # Azul
    12: '#4daf4a',   # Verde
    20: '#984ea3',   # Roxo
}

# Estilos de linha
LINE_STYLES = {
    1: '-',
    4: '--',
    12: '-.',
    20: ':',
}

def load_epsilon_data(sigma, goal=None, times=0):
    """Carrega os dados de epsilon de um arquivo h5."""
    if goal is None:
        goal = f'sigma_{sigma}'
    filename = f"{DATASET}_{ALGORITHM}_sigma{float(sigma)}_{goal}_{times}_epsilon.h5"
    filepath = os.path.join(RESULTS_PATH, filename)

    if not os.path.exists(filepath):
        print(f"Arquivo nao encontrado: {filepath}")
        return None, None

    try:
        with h5py.File(filepath, 'r') as hf:
            epsilon = np.array(hf['rs_epsilon'])
            rounds = np.array(hf['rounds'])
            print(f"Sigma={sigma}: {len(epsilon)} rodadas carregadas")
            return rounds, epsilon
    except Exception as e:
        print(f"Erro ao carregar {filepath}: {e}")
        return None, None

def plot_privacy_budget():
    """Plota o grafico de orcamento de privacidade."""
    plt.figure(figsize=(12, 8))

    data_found = False

    for sigma in SIGMA_VALUES:
        rounds, epsilon = load_epsilon_data(sigma, goal=f'sigma_{sigma}')

        if rounds is not None and epsilon is not None:
            data_found = True
            plt.plot(
                rounds, epsilon,
                color=COLORS[sigma],
                linestyle=LINE_STYLES[sigma],
                linewidth=2.5,
                marker='o',
                markersize=4,
                label=f'$\\sigma$ = {sigma}'
            )

    if not data_found:
        print("\nNenhum dado encontrado!")
        print("Execute primeiro os experimentos com FedALA e DP.")
        return

    plt.xlabel('Rodada de Comunicacao', fontsize=14)
    plt.ylabel('Orcamento de Privacidade ($\\varepsilon$)', fontsize=14)
    plt.title('FedALA: Orcamento de Privacidade vs Rodadas de Comunicacao\n(Privacidade Diferencial com diferentes valores de $\\sigma$)', fontsize=16)
    plt.legend(loc='upper left', fontsize=12, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    # Adicionar anotacoes
    plt.text(0.98, 0.02,
             f'Dataset: {DATASET.upper()}\nAlgoritmo: {ALGORITHM}\n$\\delta$ = 1e-5',
             transform=plt.gca().transAxes,
             fontsize=10,
             verticalalignment='bottom',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # Criar pasta de saida se nao existir
    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Salvar o grafico
    output_path = os.path.join(OUTPUT_PATH, 'privacy_budget_FedALA.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nGrafico salvo em: {output_path}")

    # Salvar tambem em PDF
    output_pdf = os.path.join(OUTPUT_PATH, 'privacy_budget_FedALA.pdf')
    plt.savefig(output_pdf, format='pdf', bbox_inches='tight')
    print(f"Grafico PDF salvo em: {output_pdf}")

    plt.show()

def print_summary():
    """Imprime um resumo dos dados de epsilon."""
    print("\n" + "="*60)
    print("RESUMO DO ORCAMENTO DE PRIVACIDADE - FEDALA")
    print("="*60)

    for sigma in SIGMA_VALUES:
        rounds, epsilon = load_epsilon_data(sigma, goal=f'sigma_{sigma}')

        if epsilon is not None:
            print(f"\nSigma = {sigma}:")
            print(f"  - Epsilon inicial: {epsilon[0]:.4f}")
            print(f"  - Epsilon final: {epsilon[-1]:.4f}")
            print(f"  - Epsilon medio: {np.mean(epsilon):.4f}")
            print(f"  - Epsilon maximo: {np.max(epsilon):.4f}")

def main():
    print("="*60)
    print("PLOTAGEM DO ORCAMENTO DE PRIVACIDADE - FEDALA")
    print("="*60)

    print_summary()
    plot_privacy_budget()

if __name__ == "__main__":
    main()
