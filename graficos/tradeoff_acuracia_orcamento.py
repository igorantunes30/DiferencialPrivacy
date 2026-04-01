#!/usr/bin/env python
"""
Gráfico de Trade-off: Acurácia vs Orçamento de Privacidade
Seguindo o template do grafico_FedALA.png
"""

import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Configurações
SIGMA_VALUES = [1, 4, 12, 20]
DATASET = 'Cifar10'
RESULTS_PATH = '../results/'
OUTPUT_PATH = './'

# Cores para cada sigma (mesmo padrão do grafico_FedALA.png)
COLORS = {
    1: '#1f77b4',    # Azul
    4: '#ff7f0e',    # Laranja
    12: '#2ca02c',   # Verde
    20: '#d62728',   # Vermelho
}

# Estilos de linha
LINE_STYLES = {
    1: '-',
    4: '--',
    12: '-.',
    20: ':',
}

# Marcadores
MARKERS = {
    1: 'o',
    4: 's',
    12: '^',
    20: 'D',
}


def load_accuracy_data(algorithm, sigma):
    """Carrega os dados de acurácia de um arquivo h5."""
    # Tentar diferentes padrões de nome de arquivo
    patterns = [
        f"{DATASET}_{algorithm}_sigma_{sigma}_0.h5",
        f"{DATASET}_{algorithm}_sigma{float(sigma)}_{sigma}_0.h5",
    ]

    for filename in patterns:
        filepath = os.path.join(RESULTS_PATH, filename)
        if os.path.exists(filepath):
            try:
                with h5py.File(filepath, 'r') as hf:
                    accuracy = np.array(hf['rs_test_acc']) * 100  # Converter para %
                    rounds = np.arange(1, len(accuracy) + 1)
                    print(f"{algorithm} σ={sigma}: {len(accuracy)} rodadas, acc final={accuracy[-1]:.2f}%")
                    return rounds, accuracy
            except Exception as e:
                print(f"Erro ao carregar {filepath}: {e}")

    print(f"Arquivo não encontrado para {algorithm} σ={sigma}")
    return None, None


def load_epsilon_data(algorithm, sigma):
    """Carrega os dados de epsilon de um arquivo h5."""
    goal = f'sigma_{sigma}'
    filename = f"{DATASET}_{algorithm}_sigma{float(sigma)}_{goal}_{0}_epsilon.h5"
    filepath = os.path.join(RESULTS_PATH, filename)

    if os.path.exists(filepath):
        try:
            with h5py.File(filepath, 'r') as hf:
                epsilon = np.array(hf['rs_epsilon'])
                rounds = np.arange(1, len(epsilon) + 1)
                return rounds, epsilon
        except Exception as e:
            print(f"Erro ao carregar epsilon {filepath}: {e}")

    return None, None


def plot_tradeoff_accuracy_rounds(algorithm='FedALA'):
    """Plota gráfico de acurácia vs rodadas para diferentes sigmas."""
    plt.figure(figsize=(12, 8))

    data_found = False

    for sigma in SIGMA_VALUES:
        rounds, accuracy = load_accuracy_data(algorithm, sigma)

        if rounds is not None and accuracy is not None:
            data_found = True
            plt.plot(
                rounds, accuracy,
                color=COLORS[sigma],
                linestyle=LINE_STYLES[sigma],
                linewidth=2.5,
                marker=MARKERS[sigma],
                markersize=6,
                markevery=2,  # Marcador a cada 2 pontos
                label=f'σ = {sigma}'
            )

    if not data_found:
        print(f"\nNenhum dado encontrado para {algorithm}!")
        return False

    plt.xlabel('Rodadas de Comunicação', fontsize=14)
    plt.ylabel('Acurácia de Teste (%)', fontsize=14)
    plt.title(f'{algorithm} com DP - Acurácia vs Rodadas de Comunicação\n(CIFAR-10)', fontsize=16)
    plt.legend(loc='lower right', fontsize=12, framealpha=0.9)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.tight_layout()

    # Salvar
    output_file = os.path.join(OUTPUT_PATH, f'tradeoff_{algorithm}_acuracia.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nGráfico salvo em: {output_file}")

    plt.close()
    return True


def plot_tradeoff_epsilon_accuracy():
    """Plota gráfico de trade-off: Epsilon final vs Acurácia final."""
    fig, ax = plt.subplots(figsize=(12, 8))

    algorithms = ['FedAvg', 'FedALA']
    algo_colors = {'FedAvg': '#1f77b4', 'FedALA': '#2ca02c'}
    algo_markers = {'FedAvg': 'o', 'FedALA': 's'}

    for algorithm in algorithms:
        epsilons = []
        accuracies = []
        sigmas_found = []

        for sigma in SIGMA_VALUES:
            _, accuracy = load_accuracy_data(algorithm, sigma)
            _, epsilon = load_epsilon_data(algorithm, sigma)

            if accuracy is not None and epsilon is not None:
                epsilons.append(epsilon[-1])
                accuracies.append(accuracy[-1])
                sigmas_found.append(sigma)

        if epsilons:
            # Ordenar por epsilon
            sorted_data = sorted(zip(epsilons, accuracies, sigmas_found))
            epsilons, accuracies, sigmas_found = zip(*sorted_data)

            ax.plot(
                epsilons, accuracies,
                color=algo_colors[algorithm],
                marker=algo_markers[algorithm],
                markersize=12,
                linewidth=2.5,
                label=algorithm
            )

            # Anotações com sigma
            for e, a, s in zip(epsilons, accuracies, sigmas_found):
                ax.annotate(f'σ={s}', (e, a),
                           textcoords="offset points",
                           xytext=(8, 5),
                           fontsize=10)

    ax.set_xlabel('Orçamento de Privacidade (ε - Epsilon)', fontsize=14)
    ax.set_ylabel('Acurácia de Teste (%)', fontsize=14)
    ax.set_title('Trade-off: Acurácia vs Orçamento de Privacidade\n(CIFAR-10)', fontsize=16)
    ax.legend(loc='lower right', fontsize=12, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout()

    output_file = os.path.join(OUTPUT_PATH, 'tradeoff_epsilon_acuracia.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Gráfico salvo em: {output_file}")

    plt.close()


def plot_combined_tradeoff():
    """Plota gráfico combinado de trade-off (2 painéis)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    algorithms = ['FedAvg', 'FedALA']

    # Painel 1: Acurácia vs Sigma (barras agrupadas)
    ax1 = axes[0]

    x = np.arange(len(SIGMA_VALUES))
    width = 0.35

    for idx, algorithm in enumerate(algorithms):
        accuracies = []
        for sigma in SIGMA_VALUES:
            _, accuracy = load_accuracy_data(algorithm, sigma)
            if accuracy is not None:
                accuracies.append(accuracy[-1])
            else:
                accuracies.append(0)

        offset = width * (idx - 0.5)
        bars = ax1.bar(x + offset, accuracies, width, label=algorithm)

        # Adicionar valores nas barras
        for bar, acc in zip(bars, accuracies):
            if acc > 0:
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                        f'{acc:.1f}%', ha='center', va='bottom', fontsize=9)

    ax1.set_xlabel('Sigma (σ)', fontsize=14)
    ax1.set_ylabel('Acurácia de Teste (%)', fontsize=14)
    ax1.set_title('Acurácia Final por Nível de Ruído', fontsize=14)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'σ={s}' for s in SIGMA_VALUES])
    ax1.legend(loc='upper right', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, 90)

    # Painel 2: Curvas de Acurácia ao longo das rodadas
    ax2 = axes[1]

    for algorithm in algorithms:
        linestyle = '-' if algorithm == 'FedALA' else '--'

        for sigma in [1, 4, 12]:  # Sigmas principais
            rounds, accuracy = load_accuracy_data(algorithm, sigma)

            if rounds is not None and accuracy is not None:
                alpha = 1.0 if algorithm == 'FedALA' else 0.6
                ax2.plot(
                    rounds, accuracy,
                    color=COLORS[sigma],
                    linestyle=linestyle,
                    linewidth=2 if algorithm == 'FedALA' else 1.5,
                    marker=MARKERS[sigma] if algorithm == 'FedALA' else None,
                    markersize=5,
                    markevery=3,
                    alpha=alpha,
                    label=f'{algorithm} σ={sigma}'
                )

    ax2.set_xlabel('Rodadas de Comunicação', fontsize=14)
    ax2.set_ylabel('Acurácia de Teste (%)', fontsize=14)
    ax2.set_title('Evolução da Acurácia durante o Treinamento', fontsize=14)
    ax2.legend(loc='lower right', fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle('Trade-off Privacidade-Utilidade no Aprendizado Federado (CIFAR-10)',
                fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    output_file = os.path.join(OUTPUT_PATH, 'tradeoff_acuracia_orcamento.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Gráfico combinado salvo em: {output_file}")

    plt.close()


def main():
    print("=" * 60)
    print("GRÁFICO DE TRADE-OFF: ACURÁCIA vs ORÇAMENTO DE PRIVACIDADE")
    print("=" * 60)

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # Gráfico 1: Acurácia vs Rodadas para FedALA
    print("\n--- Gerando gráfico FedALA ---")
    plot_tradeoff_accuracy_rounds('FedALA')

    # Gráfico 2: Acurácia vs Rodadas para FedAvg
    print("\n--- Gerando gráfico FedAvg ---")
    plot_tradeoff_accuracy_rounds('FedAvg')

    # Gráfico 3: Trade-off Epsilon vs Acurácia
    print("\n--- Gerando gráfico Epsilon vs Acurácia ---")
    plot_tradeoff_epsilon_accuracy()

    # Gráfico 4: Combinado
    print("\n--- Gerando gráfico combinado ---")
    plot_combined_tradeoff()

    print("\n" + "=" * 60)
    print("Gráficos gerados com sucesso!")
    print("=" * 60)


if __name__ == "__main__":
    main()
