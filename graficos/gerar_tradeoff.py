#!/usr/bin/env python
"""
Gráfico de Trade-off: Acurácia vs Orçamento de Privacidade (Epsilon)
Para PFLlib-DP
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Configuração de estilo
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['legend.fontsize'] = 11

# Diretório de resultados
RESULTS_DIR = Path("/mnt/e/DP_lacis/Code/PFLlib-DP/results")
OUTPUT_DIR = Path("/mnt/e/DP_lacis/Code/PFLlib-DP/graficos")

def load_h5_data(filepath):
    """Carrega dados de um arquivo H5."""
    data = {}
    try:
        with h5py.File(filepath, 'r') as f:
            for key in f.keys():
                data[key] = np.array(f[key])
    except Exception as e:
        print(f"Erro ao carregar {filepath}: {e}")
    return data

def get_final_accuracy(data):
    """Retorna a acurácia final (última rodada)."""
    if 'rs_test_acc' in data:
        return data['rs_test_acc'][-1] * 100  # Converter para porcentagem
    return None

def get_best_accuracy(data):
    """Retorna a melhor acurácia."""
    if 'rs_test_acc' in data:
        return np.max(data['rs_test_acc']) * 100
    return None

def get_final_epsilon(data):
    """Retorna o epsilon final."""
    if 'rs_epsilon' in data:
        return data['rs_epsilon'][-1]
    return None

def collect_tradeoff_data():
    """Coleta dados de trade-off de todos os experimentos."""
    results = {
        'FedAvg': {'sigmas': [], 'accuracies': [], 'epsilons': [], 'best_accs': []},
        'FedALA': {'sigmas': [], 'accuracies': [], 'epsilons': [], 'best_accs': []},
        'SCAFFOLD': {'sigmas': [], 'accuracies': [], 'epsilons': [], 'best_accs': []}
    }

    # Mapear sigma para epsilon estimado (baseado em composição DP)
    # epsilon ≈ sqrt(2 * ln(1.25/delta)) * (sensibilidade / sigma) * sqrt(num_rounds)
    # Para simplificar, usamos valores aproximados
    sigma_to_epsilon_approx = {
        0.0: 0,      # Sem DP
        0.1: 50.0,   # Muito baixo sigma = alto epsilon
        0.5: 10.0,
        1.0: 5.0,
        4.0: 1.25,
        12.0: 0.42,
        20.0: 0.25
    }

    # Coletar dados dos arquivos com sigma
    sigma_files = {
        'FedAvg': [
            ('Cifar10_FedAvg_sigma_1_0.h5', 'Cifar10_FedAvg_sigma1.0_sigma_1_0_epsilon.h5', 1.0),
            ('Cifar10_FedAvg_sigma_4_0.h5', 'Cifar10_FedAvg_sigma4.0_sigma_4_0_epsilon.h5', 4.0),
            ('Cifar10_FedAvg_sigma_12_0.h5', 'Cifar10_FedAvg_sigma12.0_sigma_12_0_epsilon.h5', 12.0),
            ('Cifar10_FedAvg_sigma_20_0.h5', 'Cifar10_FedAvg_sigma20.0_sigma_20_0_epsilon.h5', 20.0),
        ],
        'FedALA': [
            ('Cifar10_FedALA_sigma_1_0.h5', 'Cifar10_FedALA_sigma1.0_sigma_1_0_epsilon.h5', 1.0),
            ('Cifar10_FedALA_sigma_4_0.h5', 'Cifar10_FedALA_sigma4.0_sigma_4_0_epsilon.h5', 4.0),
            ('Cifar10_FedALA_sigma_12_0.h5', 'Cifar10_FedALA_sigma12.0_sigma_12_0_epsilon.h5', 12.0),
        ]
    }

    # Adicionar dados sem DP como baseline
    baseline_files = {
        'FedAvg': 'Cifar10_FedAvg_sem_dp_0.h5',
        'FedALA': 'Cifar10_FedALA_sem_dp_0.h5',
    }

    # Carregar baselines (sem DP = epsilon infinito, representado como 0 no gráfico invertido)
    for algo, filename in baseline_files.items():
        filepath = RESULTS_DIR / filename
        if filepath.exists():
            data = load_h5_data(filepath)
            acc = get_final_accuracy(data)
            best_acc = get_best_accuracy(data)
            if acc is not None:
                results[algo]['sigmas'].append(0)
                results[algo]['accuracies'].append(acc)
                results[algo]['epsilons'].append(float('inf'))  # Sem privacidade
                results[algo]['best_accs'].append(best_acc)
                print(f"{algo} (sem DP): Acc={acc:.2f}%, Best={best_acc:.2f}%")

    # Carregar dados com DP
    for algo, files in sigma_files.items():
        for acc_file, eps_file, sigma in files:
            acc_path = RESULTS_DIR / acc_file
            eps_path = RESULTS_DIR / eps_file

            if acc_path.exists():
                acc_data = load_h5_data(acc_path)
                acc = get_final_accuracy(acc_data)
                best_acc = get_best_accuracy(acc_data)

                # Tentar carregar epsilon real
                epsilon = None
                if eps_path.exists():
                    eps_data = load_h5_data(eps_path)
                    epsilon = get_final_epsilon(eps_data)

                # Se não tiver epsilon, usar aproximação
                if epsilon is None:
                    epsilon = sigma_to_epsilon_approx.get(sigma, sigma)

                if acc is not None:
                    results[algo]['sigmas'].append(sigma)
                    results[algo]['accuracies'].append(acc)
                    results[algo]['epsilons'].append(epsilon)
                    results[algo]['best_accs'].append(best_acc if best_acc else acc)
                    print(f"{algo} (σ={sigma}): Acc={acc:.2f}%, ε={epsilon:.2f}, Best={best_acc:.2f}%")

    return results

def plot_tradeoff_accuracy_vs_epsilon(results):
    """Plota gráfico de trade-off: Acurácia vs Epsilon."""
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = {'FedAvg': '#2196F3', 'FedALA': '#4CAF50', 'SCAFFOLD': '#FF9800'}
    markers = {'FedAvg': 'o', 'FedALA': 's', 'SCAFFOLD': '^'}

    for algo, data in results.items():
        if len(data['epsilons']) > 0:
            # Filtrar epsilon infinito para plotagem
            valid_indices = [i for i, e in enumerate(data['epsilons']) if e != float('inf')]

            if valid_indices:
                epsilons = [data['epsilons'][i] for i in valid_indices]
                accuracies = [data['accuracies'][i] for i in valid_indices]
                sigmas = [data['sigmas'][i] for i in valid_indices]

                # Ordenar por epsilon
                sorted_data = sorted(zip(epsilons, accuracies, sigmas))
                epsilons, accuracies, sigmas = zip(*sorted_data)

                ax.plot(epsilons, accuracies,
                       marker=markers[algo],
                       color=colors[algo],
                       linewidth=2.5,
                       markersize=10,
                       label=algo,
                       linestyle='-')

                # Adicionar anotações com sigma
                for e, a, s in zip(epsilons, accuracies, sigmas):
                    ax.annotate(f'σ={s}', (e, a),
                               textcoords="offset points",
                               xytext=(5, 5),
                               fontsize=9,
                               alpha=0.8)

            # Plotar baseline (sem DP) como linha horizontal tracejada
            inf_indices = [i for i, e in enumerate(data['epsilons']) if e == float('inf')]
            if inf_indices:
                baseline_acc = data['accuracies'][inf_indices[0]]
                ax.axhline(y=baseline_acc, color=colors[algo], linestyle='--',
                          alpha=0.5, linewidth=1.5,
                          label=f'{algo} (sem DP): {baseline_acc:.1f}%')

    ax.set_xlabel('Orçamento de Privacidade (ε - Epsilon)', fontsize=14)
    ax.set_ylabel('Acurácia de Teste (%)', fontsize=14)
    ax.set_title('Trade-off: Acurácia vs Orçamento de Privacidade\n(CIFAR-10)', fontsize=16)

    # Escala logarítmica para epsilon (melhor visualização)
    ax.set_xscale('log')

    ax.legend(loc='lower right', framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Adicionar região de privacidade
    ax.axvspan(0, 1, alpha=0.1, color='green', label='Alta Privacidade')
    ax.axvspan(1, 10, alpha=0.1, color='yellow')
    ax.axvspan(10, 100, alpha=0.1, color='red')

    # Anotações de regiões
    ax.text(0.3, 45, 'Alta\nPrivacidade', fontsize=10, ha='center', alpha=0.7)
    ax.text(3, 45, 'Média\nPrivacidade', fontsize=10, ha='center', alpha=0.7)
    ax.text(30, 45, 'Baixa\nPrivacidade', fontsize=10, ha='center', alpha=0.7)

    plt.tight_layout()

    # Salvar
    output_path = OUTPUT_DIR / 'tradeoff_acuracia_epsilon.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nGráfico salvo em: {output_path}")

    # Salvar também em PDF
    pdf_path = OUTPUT_DIR / 'tradeoff_acuracia_epsilon.pdf'
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')
    print(f"PDF salvo em: {pdf_path}")

    plt.close()

def plot_tradeoff_accuracy_vs_sigma(results):
    """Plota gráfico de trade-off: Acurácia vs Sigma."""
    fig, ax = plt.subplots(figsize=(12, 8))

    colors = {'FedAvg': '#2196F3', 'FedALA': '#4CAF50', 'SCAFFOLD': '#FF9800'}
    markers = {'FedAvg': 'o', 'FedALA': 's', 'SCAFFOLD': '^'}

    for algo, data in results.items():
        if len(data['sigmas']) > 0:
            # Filtrar sigma = 0 (sem DP)
            valid_indices = [i for i, s in enumerate(data['sigmas']) if s > 0]

            if valid_indices:
                sigmas = [data['sigmas'][i] for i in valid_indices]
                accuracies = [data['accuracies'][i] for i in valid_indices]
                best_accs = [data['best_accs'][i] for i in valid_indices]

                # Ordenar por sigma
                sorted_data = sorted(zip(sigmas, accuracies, best_accs))
                sigmas, accuracies, best_accs = zip(*sorted_data)

                # Plotar acurácia final
                ax.plot(sigmas, accuracies,
                       marker=markers[algo],
                       color=colors[algo],
                       linewidth=2.5,
                       markersize=10,
                       label=f'{algo} (Final)',
                       linestyle='-')

                # Plotar melhor acurácia
                ax.plot(sigmas, best_accs,
                       marker=markers[algo],
                       color=colors[algo],
                       linewidth=1.5,
                       markersize=8,
                       label=f'{algo} (Melhor)',
                       linestyle='--',
                       alpha=0.6)

            # Plotar baseline (sem DP)
            zero_indices = [i for i, s in enumerate(data['sigmas']) if s == 0]
            if zero_indices:
                baseline_acc = data['accuracies'][zero_indices[0]]
                ax.axhline(y=baseline_acc, color=colors[algo], linestyle=':',
                          alpha=0.5, linewidth=2,
                          label=f'{algo} (sem DP): {baseline_acc:.1f}%')

    ax.set_xlabel('Sigma (σ) - Escala de Ruído DP', fontsize=14)
    ax.set_ylabel('Acurácia de Teste (%)', fontsize=14)
    ax.set_title('Trade-off: Acurácia vs Nível de Ruído (Sigma)\n(CIFAR-10)', fontsize=16)

    ax.legend(loc='best', framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)

    # Adicionar seta indicando direção de privacidade
    ax.annotate('', xy=(20, 75), xytext=(1, 75),
                arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    ax.text(10, 77, '→ Maior Privacidade', fontsize=11, ha='center', color='gray')

    plt.tight_layout()

    # Salvar
    output_path = OUTPUT_DIR / 'tradeoff_acuracia_sigma.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Gráfico salvo em: {output_path}")

    plt.close()

def plot_combined_tradeoff(results):
    """Plota gráfico combinado de trade-off."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    colors = {'FedAvg': '#2196F3', 'FedALA': '#4CAF50', 'SCAFFOLD': '#FF9800'}
    markers = {'FedAvg': 'o', 'FedALA': 's', 'SCAFFOLD': '^'}

    # --- Subplot 1: Acurácia vs Sigma ---
    ax1 = axes[0]
    for algo, data in results.items():
        if len(data['sigmas']) > 0:
            valid_indices = [i for i, s in enumerate(data['sigmas']) if s > 0]
            if valid_indices:
                sigmas = [data['sigmas'][i] for i in valid_indices]
                accuracies = [data['accuracies'][i] for i in valid_indices]

                sorted_data = sorted(zip(sigmas, accuracies))
                sigmas, accuracies = zip(*sorted_data)

                ax1.plot(sigmas, accuracies,
                        marker=markers[algo],
                        color=colors[algo],
                        linewidth=2.5,
                        markersize=12,
                        label=algo)

            # Baseline
            zero_indices = [i for i, s in enumerate(data['sigmas']) if s == 0]
            if zero_indices:
                baseline_acc = data['accuracies'][zero_indices[0]]
                ax1.axhline(y=baseline_acc, color=colors[algo], linestyle='--',
                           alpha=0.4, linewidth=2)

    ax1.set_xlabel('Sigma (σ)', fontsize=14)
    ax1.set_ylabel('Acurácia (%)', fontsize=14)
    ax1.set_title('Acurácia vs Nível de Ruído', fontsize=14)
    ax1.legend(loc='upper right', framealpha=0.9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(40, 85)

    # Colorir fundo
    ax1.axvspan(0, 2, alpha=0.15, color='red', label='Baixa Privacidade')
    ax1.axvspan(2, 8, alpha=0.15, color='yellow')
    ax1.axvspan(8, 25, alpha=0.15, color='green')

    # --- Subplot 2: Perda de Acurácia vs Sigma ---
    ax2 = axes[1]

    for algo, data in results.items():
        if len(data['sigmas']) > 0:
            # Encontrar baseline
            zero_indices = [i for i, s in enumerate(data['sigmas']) if s == 0]
            if zero_indices:
                baseline_acc = data['accuracies'][zero_indices[0]]

                valid_indices = [i for i, s in enumerate(data['sigmas']) if s > 0]
                if valid_indices:
                    sigmas = [data['sigmas'][i] for i in valid_indices]
                    losses = [baseline_acc - data['accuracies'][i] for i in valid_indices]

                    sorted_data = sorted(zip(sigmas, losses))
                    sigmas, losses = zip(*sorted_data)

                    ax2.plot(sigmas, losses,
                            marker=markers[algo],
                            color=colors[algo],
                            linewidth=2.5,
                            markersize=12,
                            label=algo)

    ax2.set_xlabel('Sigma (σ)', fontsize=14)
    ax2.set_ylabel('Perda de Acurácia (pp)', fontsize=14)
    ax2.set_title('Custo de Privacidade', fontsize=14)
    ax2.legend(loc='upper left', framealpha=0.9)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)

    # Anotação
    ax2.annotate('Maior σ = Mais privacidade\nmas mais perda de acurácia',
                xy=(15, 20), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle('Trade-off Privacidade-Utilidade no Aprendizado Federado (CIFAR-10)',
                fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    # Salvar
    output_path = OUTPUT_DIR / 'tradeoff_combinado.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Gráfico combinado salvo em: {output_path}")

    pdf_path = OUTPUT_DIR / 'tradeoff_combinado.pdf'
    plt.savefig(pdf_path, bbox_inches='tight', facecolor='white')

    plt.close()

def main():
    print("=" * 60)
    print("Gerando Gráficos de Trade-off: Acurácia vs Orçamento de Privacidade")
    print("=" * 60)

    # Garantir que o diretório de saída existe
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Coletar dados
    print("\nColetando dados dos experimentos...")
    results = collect_tradeoff_data()

    # Gerar gráficos
    print("\nGerando gráficos...")

    plot_tradeoff_accuracy_vs_sigma(results)
    plot_tradeoff_accuracy_vs_epsilon(results)
    plot_combined_tradeoff(results)

    print("\n" + "=" * 60)
    print("Gráficos gerados com sucesso!")
    print("=" * 60)

if __name__ == '__main__':
    main()
