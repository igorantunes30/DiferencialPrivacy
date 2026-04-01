import h5py
import matplotlib.pyplot as plt
import numpy as np
import os

def load_data(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    base_dir = os.path.dirname(script_dir)
    filepath = os.path.join(base_dir, "results", f"{filename}.h5")
    
    if os.path.exists(filepath):
        with h5py.File(filepath, 'r') as hf:
            return np.array(hf.get('rs_test_acc'))
    else:
        print(f"Aviso: Arquivo não encontrado -> {filepath}")
        return None

def main():
    # --- PARTE NOVA PARA DEBUG: Lista os arquivos reais na pasta ---
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(os.path.dirname(script_dir), "results")
    
    print(f"\nProcurando na pasta: {results_dir}")
    if os.path.exists(results_dir):
        arquivos_reais = [f for f in os.listdir(results_dir) if f.endswith('.h5')]
        if arquivos_reais:
            print("Arquivos .h5 que REALMENTE existem nesta pasta:")
            for arq in arquivos_reais:
                print(f" -> {arq}")
        else:
            print("NENHUM arquivo .h5 foi encontrado na pasta results!")
    else:
        print("A pasta 'results' não existe!")
    print("-" * 60)
    # ---------------------------------------------------------------

    dataset = "Cifar10"
    times = "0" 
    
    # Define as cores para cada algoritmo no gráfico geral
    algoritmos = {
        "FedAvg": "tab:blue",
        "SCAFFOLD": "tab:orange",
        "FedALA": "tab:green"
    }
    
    # Define os estilos de linha e marcadores para cada nível de DP
    estilos_dp = {
        "Sem DP": {"suffix": "sem_dp", "fmt": "-o"},
        "DP $\sigma=0.1$": {"suffix": "com_dp_0.1", "fmt": "--s"},
        "DP $\sigma=0.5$": {"suffix": "com_dp_0.5", "fmt": "-.^"},
        "DP $\sigma=1.0$": {"suffix": "com_dp_1.0", "fmt": ":D"},
    }

    # =====================================================================
    # 1. GERAR O GRÁFICO GERAL (Todos juntos)
    # =====================================================================
    plt.figure(figsize=(14, 8))
    dados_encontrados = False
    
    for algo, cor in algoritmos.items():
        for label_dp, config in estilos_dp.items():
            filename = f"{dataset}_{algo}_{config['suffix']}_{times}"
            data = load_data(filename)
            
            if data is not None:
                dados_encontrados = True
                nome_linha = f"{algo} ({label_dp})"
                plt.plot(data, config['fmt'], color=cor, label=nome_linha, markersize=5, linewidth=1.5)

    if not dados_encontrados:
        print("\nNenhum dado foi encontrado com os nomes esperados.")
        return

    plt.title('Comparação Geral: FedAvg, SCAFFOLD e FedALA (Com e Sem DP)', fontsize=16)
    plt.xlabel('Global Communication Round', fontsize=14)
    plt.ylabel('Test Accuracy', fontsize=14)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, edgecolor='black', fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    
    output_img_geral = 'grafico_todos_juntos.png'
    plt.savefig(output_img_geral, dpi=300, bbox_inches='tight')
    print(f"\n✅ Gráfico unificado gerado com sucesso: {output_img_geral}")
    plt.close() # Fecha a figura para não misturar com as próximas

    # =====================================================================
    # 2. GERAR OS GRÁFICOS SEPARADOS POR ALGORITMO
    # =====================================================================
    # Cores distintas para os níveis de DP nos gráficos individuais
    cores_dp = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for algo in algoritmos.keys():
        plt.figure(figsize=(10, 6))
        dados_encontrados_algo = False
        
        for (label_dp, config), cor_dp in zip(estilos_dp.items(), cores_dp):
            filename = f"{dataset}_{algo}_{config['suffix']}_{times}"
            data = load_data(filename)
            
            if data is not None:
                dados_encontrados_algo = True
                plt.plot(data, config['fmt'], color=cor_dp, label=f"{algo} ({label_dp})", markersize=6, linewidth=2)
        
        if dados_encontrados_algo:
            plt.title(f'Desempenho: {algo} (Com e Sem DP)', fontsize=16)
            plt.xlabel('Global Communication Round', fontsize=14)
            plt.ylabel('Test Accuracy', fontsize=14)
            
            # Legenda dentro do gráfico, já que são poucas linhas (4 linhas)
            plt.legend(loc="best", frameon=True, edgecolor='black', fontsize=11)
            
            plt.grid(True, linestyle='--', alpha=0.5)
            plt.tight_layout()
            
            output_img_individual = f'grafico_{algo}.png'
            plt.savefig(output_img_individual, dpi=300, bbox_inches='tight')
            print(f"✅ Gráfico individual gerado com sucesso: {output_img_individual}")
        
        plt.close() # Fecha a figura atual para iniciar a do próximo algoritmo

if __name__ == "__main__":
    main()
