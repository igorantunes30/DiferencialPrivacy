# Configuração da Máquina para PFLlib-DP com Otimização de Sigma

Este guia descreve como configurar o ambiente para executar o sistema de Aprendizado Federado com Privacidade Diferencial e otimização de ruído via Algoritmo Genético.

---

## 1. Requisitos de Hardware

### Mínimo
- CPU: 4+ cores
- RAM: 16 GB
- GPU: NVIDIA com 8+ GB VRAM (suporte CUDA)
- Armazenamento: 20 GB livres

### Recomendado (para otimização)
- CPU: 8+ cores
- RAM: 32 GB
- GPU: 2x NVIDIA RTX 4090 (ou equivalente)
- Armazenamento: 50 GB SSD

---

## 2. Sistema Operacional

### Linux (Recomendado)
- Ubuntu 20.04/22.04 LTS
- WSL2 com Ubuntu (Windows)

### Windows
- Windows 10/11 com WSL2
- Ou nativamente com Anaconda

---

## 3. Instalação do CUDA

### 3.1 Verificar GPU
```bash
nvidia-smi
```

Saída esperada:
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 535.xx       Driver Version: 535.xx       CUDA Version: 12.x    |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|===============================+======================+======================|
|   0  NVIDIA GeForce RTX 4090  |   00000000:01:00.0   |                  N/A |
|   1  NVIDIA GeForce RTX 4090  |   00000000:02:00.0   |                  N/A |
+-------------------------------+----------------------+----------------------+
```

### 3.2 Instalar CUDA Toolkit (se necessário)

**Ubuntu:**
```bash
# Adicionar repositório NVIDIA
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Instalar CUDA 12.x
sudo apt-get install cuda-toolkit-12-4
```

**Adicionar ao PATH (~/.bashrc):**
```bash
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

### 3.3 Verificar instalação
```bash
nvcc --version
```

---

## 4. Configuração do Python

### 4.1 Instalar Miniconda/Anaconda

```bash
# Baixar Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh

# Instalar
bash Miniconda3-latest-Linux-x86_64.sh

# Reiniciar terminal ou:
source ~/.bashrc
```

### 4.2 Criar ambiente virtual

```bash
# Criar ambiente com Python 3.10
conda create -n pflibdp python=3.10 -y

# Ativar ambiente
conda activate pflibdp
```

---

## 5. Instalação de Dependências

### 5.1 PyTorch com CUDA

```bash
# PyTorch 2.x com CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**Verificar instalação:**
```python
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA disponível: {torch.cuda.is_available()}'); print(f'GPUs: {torch.cuda.device_count()}')"
```

Saída esperada:
```
PyTorch: 2.x.x
CUDA disponível: True
GPUs: 2
```

### 5.2 Opacus (Privacidade Diferencial)

```bash
pip install opacus
```

**Verificar:**
```python
python -c "from opacus import PrivacyEngine; print('Opacus OK')"
```

### 5.3 Dependências adicionais

```bash
pip install numpy scipy scikit-learn matplotlib h5py tensorboard
```

### 5.4 Instalação completa (requirements.txt)

Crie o arquivo `requirements.txt`:
```txt
torch>=2.0.0
torchvision>=0.15.0
torchaudio>=2.0.0
opacus>=1.4.0
numpy>=1.24.0
scipy>=1.10.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
h5py>=3.8.0
tensorboard>=2.12.0
```

Instalar:
```bash
pip install -r requirements.txt
```

---

## 6. Preparação dos Datasets

### 6.1 Estrutura de diretórios

```
PFLlib-DP/
├── dataset/
│   ├── mnist/
│   ├── Cifar10/
│   └── ...
├── system/
│   ├── main.py
│   ├── optimize_sigma.py
│   └── ...
└── results/
```

### 6.2 Gerar dataset MNIST

```bash
cd PFLlib-DP/dataset

# Gerar MNIST para 20 clientes (non-IID)
python generate_mnist.py noniid - dir 0.5 20
```

**Parâmetros:**
- `noniid`: Distribuição não-IID
- `dir`: Método Dirichlet
- `0.5`: Parâmetro de heterogeneidade (menor = mais heterogêneo)
- `20`: Número de clientes

### 6.3 Gerar dataset CIFAR-10

```bash
python generate_cifar10.py noniid - dir 0.5 20
```

### 6.4 Verificar dataset gerado

```bash
ls -la mnist/
# Deve conter: train/ test/ config.json
```

---

## 7. Verificação da Instalação

### 7.1 Teste rápido do sistema FL

```bash
cd PFLlib-DP/system

# Teste sem DP (rápido)
python main.py -data mnist -m cnn -algo FedAvg -gr 5 -nc 20 -dp False
```

### 7.2 Teste com DP

```bash
python main.py -data mnist -m cnn -algo FedAvg -gr 5 -nc 20 -dp True -dps 1.0
```

### 7.3 Teste do módulo de otimização

```bash
python test_optimization.py
```

Saída esperada:
```
==================================================
SIGMA OPTIMIZATION MODULE TESTS
==================================================

[TEST] Imports
----------------------------------------
  optimization module: OK
  FedAvg server: OK
  clientAVG: OK
  models: OK
  data_utils: OK
[PASS] All imports successful
...
All tests passed!
```

---

## 8. Configuração de Múltiplas GPUs

### 8.1 Verificar GPUs disponíveis

```bash
nvidia-smi -L
```

Saída:
```
GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-xxx)
GPU 1: NVIDIA GeForce RTX 4090 (UUID: GPU-xxx)
```

### 8.2 Configurar IDs das GPUs

```bash
# Usar GPUs 0 e 1
export CUDA_VISIBLE_DEVICES=0,1
```

### 8.3 Executar otimização com 2 GPUs

```bash
python optimize_sigma.py \
    -data mnist \
    -m cnn \
    -nc 20 \
    -gr 20 \
    -did 0 1
```

---

## 9. Resolução de Problemas

### 9.1 CUDA out of memory

**Solução:**
```bash
# Reduzir batch size
python optimize_sigma.py -lbs 5 ...

# Ou limpar cache CUDA
python -c "import torch; torch.cuda.empty_cache()"
```

### 9.2 Opacus incompatível com modelo

**Erro:** `NotImplementedError: Model contains unsupported modules`

**Solução:** Usar modelos compatíveis (CNN, DNN, MLP). Evitar BatchNorm com `track_running_stats=True`.

### 9.3 Dataset não encontrado

**Erro:** `FileNotFoundError: dataset/mnist/train`

**Solução:**
```bash
cd dataset
python generate_mnist.py noniid - dir 0.5 20
```

### 9.4 Import errors

**Erro:** `ModuleNotFoundError: No module named 'flcore'`

**Solução:**
```bash
cd PFLlib-DP/system
# Executar a partir do diretório system/
```

---

## 10. Comandos Úteis

### Monitorar GPUs em tempo real
```bash
watch -n 1 nvidia-smi
```

### Verificar uso de memória
```bash
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

### Matar processos GPU (se necessário)
```bash
nvidia-smi --query-compute-apps=pid --format=csv,noheader | xargs -I {} kill -9 {}
```

### Limpar cache Python
```bash
find . -type d -name __pycache__ -exec rm -rf {} +
find . -type f -name "*.pyc" -delete
```

---

## 11. Próximos Passos

Após configurar a máquina:

1. **Gerar datasets:**
   ```bash
   cd dataset && python generate_mnist.py noniid - dir 0.5 20
   ```

2. **Testar sistema básico:**
   ```bash
   cd system && python main.py -data mnist -m cnn -gr 5 -dp True -dps 1.0
   ```

3. **Executar otimização:**
   ```bash
   python optimize_sigma.py -data mnist -m cnn -gr 20 --population 10 --ga_generations 10 -did 0 1
   ```

4. **Verificar resultados:**
   ```bash
   ls results/optimization/
   ```

---

## 12. Referências

- [PyTorch Installation](https://pytorch.org/get-started/locally/)
- [Opacus Documentation](https://opacus.ai/)
- [CUDA Toolkit](https://developer.nvidia.com/cuda-toolkit)
- [PFLlib Original](https://github.com/TsingZ0/PFLlib)
