import os

# Lista de ficheiros a considerar (caminhos RELATIVOS à pasta base do projeto DPTA)
# Adicionado a pasta "system" que é o padrão do PFLlib
arquivos_relativos = [
    
    
    # Fora da Raiz do projeto (dentro de dataset)
    
    os.path.join("dataset", "generate_cifar10.py"),
    os.path.join("dataset", "utils", "dataset_utils.py"),
    os.path.join("dataset", "utils", "HAR_utils.py"),
    os.path.join("dataset", "utils", "language_utils.py"),

    
    # Raiz do projeto (dentro de system)
    os.path.join("system", "get_mean_std.py"),
    os.path.join("system", "main.py"),

    # system/utils
    os.path.join("system", "utils", "ALA.py"),
    os.path.join("system", "utils", "data_utils.py"),
    os.path.join("system", "utils", "dlg.py"),
    os.path.join("system", "utils", "mem_utils.py"),
    os.path.join("system", "utils", "privacy.py"),
    os.path.join("system", "utils", "result_utils.py"),

    # graficos
    os.path.join("system", "plot_results.py"),
    

    # system/flcore/clients
    os.path.join("system", "flcore", "clients", "clientala.py"),
    os.path.join("system", "flcore", "clients", "clientavg.py"),
    os.path.join("system", "flcore", "clients", "clientscaffold.py"),
    os.path.join("system", "flcore", "clients", "clientbase.py"),
    
    # system/flcore/servers (Corrigido os caminhos que estavam como "clients")
    os.path.join("system", "flcore", "servers", "serverala.py"),
    os.path.join("system", "flcore", "servers", "serveravg.py"),
    os.path.join("system", "flcore", "servers", "serverscaffold.py"), 
    os.path.join("system", "flcore", "servers", "serverbase.py"),
    
    # system/flcore/trainmodel
    os.path.join("system", "flcore", "trainmodel", "models.py"),
    os.path.join("system", "flcore", "trainmodel", "resnet.py"),
    os.path.join("system", "flcore", "trainmodel", "transformer.py"),
    
    # system/flcore/optimizers
    os.path.join("system", "flcore", "optimizers", "fedoptimizer.py"),
]

# Diretório base do projeto = diretório onde este script está
base_dir = os.path.dirname(os.path.abspath(__file__))

# Ficheiro de saída em TXT
output_txt = os.path.join(base_dir, "DPTA_codigo_completo.txt")

def gerar_arquivo_txt(arquivos_rel, caminho_saida):
    # Garante que o diretório de saída existe
    dir_saida = os.path.dirname(caminho_saida)
    if dir_saida and not os.path.exists(dir_saida):
        os.makedirs(dir_saida, exist_ok=True)

    with open(caminho_saida, "w", encoding="utf-8") as out:
        for rel_path in arquivos_rel:
            caminho_arquivo = os.path.join(base_dir, rel_path)

            if not os.path.isfile(caminho_arquivo):
                print(f"Aviso: ficheiro não encontrado: {caminho_arquivo}")
                continue

            try:
                with open(caminho_arquivo, "r", encoding="utf-8") as f:
                    conteudo = f.read()
            except UnicodeDecodeError:
                # Tenta ler com latin-1 se utf-8 falhar
                try:
                    with open(caminho_arquivo, "r", encoding="latin-1") as f:
                        conteudo = f.read()
                except Exception as e:
                    print(f"Erro de codificação ao ler {caminho_arquivo}: {e}")
                    continue
            except Exception as e:
                print(f"Erro ao ler {caminho_arquivo}: {e}")
                continue

            out.write("\n" + "=" * 80 + "\n")
            out.write(f"ARQUIVO: {rel_path}\n")
            out.write("=" * 80 + "\n\n")
            out.write(conteudo)
            out.write("\n\n")

        # Se quiseres pôr um texto de pesquisa no fim, coloca aqui:
        texto_pesquisa = "" 

        if texto_pesquisa.strip():
            out.write("\n" + "=" * 80 + "\n")
            out.write("TEXTO DA PESQUISA\n")
            out.write("=" * 80 + "\n\n")
            out.write(texto_pesquisa.strip())
            out.write("\n")

if __name__ == "__main__":
    print(f"Diretório base detectado: {base_dir}")
    gerar_arquivo_txt(arquivos_relativos, output_txt)
    print(f"Ficheiro TXT gerado em: {output_txt}")
