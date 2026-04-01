#!/usr/bin/env python
"""
Script para executar experimentos de privacidade diferencial com diferentes valores de sigma.
Sigma = 1, 4, 12, 20
"""

import subprocess
import sys

# Valores de sigma para testar
SIGMA_VALUES = [1, 4, 12, 20]

# Configuracoes do experimento
CONFIG = {
    'dataset': 'Cifar10',
    'model': 'cnn',
    'algorithm': 'FedAvg',
    'global_rounds': 20,
    'num_clients': 20,
    'local_epochs': 1,
    'batch_size': 10,
    'learning_rate': 0.005,
    'device': 'cuda',
    'device_id': '0',
}

def run_experiment(sigma):
    """Executa um experimento com o sigma especificado."""
    print(f"\n{'='*60}")
    print(f"Executando experimento com sigma = {sigma}")
    print(f"{'='*60}\n")

    cmd = [
        sys.executable, 'main.py',
        '-data', CONFIG['dataset'],
        '-m', CONFIG['model'],
        '-algo', CONFIG['algorithm'],
        '-gr', str(CONFIG['global_rounds']),
        '-nc', str(CONFIG['num_clients']),
        '-ls', str(CONFIG['local_epochs']),
        '-lbs', str(CONFIG['batch_size']),
        '-lr', str(CONFIG['learning_rate']),
        '-dev', CONFIG['device'],
        '-did', CONFIG['device_id'],
        '-dp', 'True',
        '-dps', str(sigma),
        '-go', f'sigma_{sigma}',
    ]

    print(f"Comando: {' '.join(cmd)}\n")

    try:
        result = subprocess.run(cmd, check=True)
        print(f"\nExperimento com sigma={sigma} concluido com sucesso!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\nErro ao executar experimento com sigma={sigma}: {e}")
        return False

def main():
    print("="*60)
    print("EXPERIMENTOS DE PRIVACIDADE DIFERENCIAL")
    print(f"Valores de Sigma: {SIGMA_VALUES}")
    print("="*60)

    results = {}

    for sigma in SIGMA_VALUES:
        success = run_experiment(sigma)
        results[sigma] = success

    print("\n" + "="*60)
    print("RESUMO DOS EXPERIMENTOS")
    print("="*60)

    for sigma, success in results.items():
        status = "OK" if success else "FALHOU"
        print(f"Sigma = {sigma}: {status}")

    print("\nExperimentos concluidos!")
    print("Execute 'python plot_privacy_budget.py' para gerar o grafico.")

if __name__ == "__main__":
    main()
