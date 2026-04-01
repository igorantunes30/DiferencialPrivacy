import subprocess
import sys
import time

def run_command(command):
    print(f"\n{'='*70}")
    print(f"🚀 INICIANDO: {command}")
    print(f"{'='*70}\n")
    
    # Executa o comando e mostra a saída no terminal em tempo real
    process = subprocess.Popen(command, shell=True)
    process.communicate() # Espera o comando terminar
    
    if process.returncode != 0:
        print(f"\n❌ [ERRO] O comando falhou: {command}")
        print("Interrompendo a execução dos próximos experimentos.")
        sys.exit(1)
        
    print(f"\n✅ CONCLUÍDO: {command}\n")
    time.sleep(2) # Pausa de 2 segundos entre os experimentos

def main():
    # Lista de todos os comandos organizados por algoritmo e nível de ruído
    commands = [
        # ==========================================
        # 1. Rodar FedAvg
        # ==========================================
        "python main.py -algo FedAvg -go sem_dp -dp False",
        "python main.py -algo FedAvg -go com_dp_0.1 -dp True -dps 0.1",
        "python main.py -algo FedAvg -go com_dp_0.5 -dp True -dps 0.5",
        "python main.py -algo FedAvg -go com_dp_1.0 -dp True -dps 1.0",
        
        # ==========================================
        # 2. Rodar SCAFFOLD
        # ==========================================
        #"python main.py -algo SCAFFOLD -go sem_dp -dp False",
        #"python main.py -algo SCAFFOLD -go com_dp_0.1 -dp True -dps 0.1",
        #"python main.py -algo SCAFFOLD -go com_dp_0.5 -dp True -dps 0.5",
        #"python main.py -algo SCAFFOLD -go com_dp_1.0 -dp True -dps 1.0",
        
        # ==========================================
        # 3. Rodar FedALA
        # ==========================================
        #"python main.py -algo FedALA -go sem_dp -dp False",
        #"python main.py -algo FedALA -go com_dp_0.1 -dp True -dps 0.1",
        #"python main.py -algo FedALA -go com_dp_0.5 -dp True -dps 0.5",
        #"python main.py -algo FedALA -go com_dp_1.0 -dp True -dps 1.0",
        
        # ==========================================
        # 4. Gerar os gráficos finais
        # ==========================================
        "python plot_results.py"
    ]

    tempo_inicio = time.time()

    for cmd in commands:
        run_command(cmd)

    tempo_total = (time.time() - tempo_inicio) / 60
    print(f"🎉 Todos os experimentos foram concluídos com sucesso!")
    print(f"⏱️  Tempo total de execução: {tempo_total:.2f} minutos.")
    print(f"📊 Verifique os gráficos gerados na pasta.")

if __name__ == "__main__":
    main()
