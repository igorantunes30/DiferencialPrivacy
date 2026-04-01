# PFLlib-DP - Documentacao Completa

> **Personalized Federated Learning Algorithm Library with Differential Privacy**

**Repositorio Original:** https://github.com/TsingZ0/PFLlib
**Citacao:** "PFLlib: Personalized Federated Learning Algorithm Library" - Zhang et al., arXiv 2312.04992 (2023)
**Licenca:** GNU General Public License v2

---

## Indice

1. [Visao Geral](#1-visao-geral)
2. [Estrutura do Projeto](#2-estrutura-do-projeto)
3. [Algoritmos Disponiveis](#3-algoritmos-disponiveis)
4. [Modelos de Redes Neurais](#4-modelos-de-redes-neurais)
5. [Datasets Suportados](#5-datasets-suportados)
6. [Configuracoes e Parametros](#6-configuracoes-e-parametros)
7. [Como Executar Experimentos](#7-como-executar-experimentos)
8. [Differential Privacy (DP)](#8-differential-privacy-dp)
9. [Dependencias](#9-dependencias)
10. [Classes e Funcoes Principais](#10-classes-e-funcoes-principais)
11. [Resultados e Outputs](#11-resultados-e-outputs)
12. [Cenarios Praticos](#12-cenarios-praticos)
13. [Estatisticas do Codigo](#13-estatisticas-do-codigo)

---

## 1. Visao Geral

O PFLlib-DP e uma biblioteca abrangente para **Aprendizado Federado Personalizado** (Personalized Federated Learning - PFL) com suporte a **Privacidade Diferencial** (Differential Privacy - DP).

### Caracteristicas Principais

- **35+ Algoritmos de FL** implementados (tradicionais e personalizados)
- **19 Datasets** suportados (imagem, texto, IoT)
- **Differential Privacy** integrada via biblioteca Opacus
- **Avaliacao de ataques** DLG (Deep Leakage from Gradients)
- **Cenarios praticos**: dropout de clientes, clientes lentos, selecao por tempo
- **Modelos diversos**: CNN, ResNet, AlexNet, MobileNet, LSTM, Transformer

---

## 2. Estrutura do Projeto

```
PFLlib-DP/
|
|-- dataset/                           # Geracao e armazenamento de datasets
|   |-- Cifar10/                      # Dados CIFAR-10 processados
|   |   |-- config.json               # Configuracao do dataset
|   |   |-- rawdata/                  # Dados brutos
|   |   |-- train/                    # Dados de treino (20 clientes: 0-19.npz)
|   |   +-- test/                     # Dados de teste (20 clientes: 0-19.npz)
|   |-- mnist/                        # Dados MNIST processados
|   |-- utils/                        # Utilitarios para datasets
|   |   |-- dataset_utils.py          # Funcoes de particionamento
|   |   |-- HAR_utils.py              # Human Activity Recognition
|   |   +-- language_utils.py         # Datasets de linguagem
|   +-- generate_*.py                 # Scripts de geracao (19 arquivos)
|
|-- system/                           # Sistema principal e algoritmos
|   |-- main.py                       # Ponto de entrada principal (548 linhas)
|   |-- run_all.py                    # Executor de experimentos em lote
|   |-- plot_results.py               # Geracao de graficos
|   |-- get_mean_std.py               # Calculo de estatisticas
|   |-- flcore/                       # Nucleo do FL
|   |   |-- clients/                  # Implementacoes de clientes (35 arquivos)
|   |   |-- servers/                  # Implementacoes de servidores (36 arquivos)
|   |   |-- trainmodel/               # Definicoes de modelos
|   |   |   |-- models.py             # Modelos basicos
|   |   |   |-- resnet.py             # Arquiteturas ResNet
|   |   |   |-- alexnet.py            # AlexNet
|   |   |   |-- bilstm.py             # BiLSTM para texto
|   |   |   |-- mobilenet_v2.py       # MobileNetV2
|   |   |   +-- transformer.py        # Transformer
|   |   +-- optimizers/
|   |       +-- fedoptimizer.py       # Otimizadores federados
|   |-- utils/                        # Utilitarios
|   |   |-- data_utils.py             # Carregamento de dados
|   |   |-- dlg.py                    # Ataque Deep Leakage from Gradients
|   |   |-- privacy.py                # Differential Privacy com Opacus
|   |   |-- mem_utils.py              # Monitoramento de memoria
|   |   |-- result_utils.py           # Agregacao de resultados
|   |   +-- ALA.py                    # Adaptive Local Aggregation
|   |-- models/                       # Modelos adicionais
|   |   |-- Cifar10/
|   |   +-- mnist/
|   +-- resultados 20 rodadas/        # Resultados de 20 execucoes
|
|-- results/                          # Armazenamento de resultados
|   |-- *.h5                          # Arquivos de resultados (HDF5)
|   +-- resultados 20 rodadas/        # Arquivo de 20 execucoes
|
|-- README.md                         # Documentacao original (52 KB)
|-- LICENSE                           # Licenca GNU GPL v2
|-- env_cuda_latest.yaml              # Configuracao do ambiente Conda
|-- structure.png                     # Diagrama de arquitetura
|-- juntafedavgsolucao.py            # Script de agregacao customizado
+-- DPTA_codigo_completo.txt         # Compilacao completa do codigo (164 KB)
```

---

## 3. Algoritmos Disponiveis

### 3.1 Algoritmos Tradicionais de FL (8)

| Algoritmo | Arquivo | Descricao | Referencia |
|-----------|---------|-----------|------------|
| **FedAvg** | `serveravg.py` | Aprendizado federado com media ponderada | AISTATS 2017 |
| **SCAFFOLD** | `serverscaffold.py` | Reducao de variancia com correcao de drift | ICML 2020 |
| **FedProx** | `serverprox.py` | Regularizacao com termo proximal | MLSys 2020 |
| **FedDyn** | `serverdyn.py` | Regularizacao dinamica | ICLR 2021 |
| **MOON** | `servermoon.py` | Aprendizado contrastivo de modelos | CVPR 2021 |
| **FedGen** | `servergen.py` | Destilacao de conhecimento sem dados | ICML 2021 |
| **FedNTD** | `serverntd.py` | Destilacao not-true | NeurIPS 2022 |
| **Local** | `serverlocal.py` | Treinamento apenas local (baseline) | - |

### 3.2 Algoritmos Personalizados de FL (27)

#### Baseados em Meta-learning
| Algoritmo | Arquivo | Descricao |
|-----------|---------|-----------|
| **Per-FedAvg** | `serverperavg.py` | Meta-learning para personalizacao (NeurIPS 2020) |

#### Baseados em Regularizacao
| Algoritmo | Arquivo | Descricao |
|-----------|---------|-----------|
| **pFedMe** | `serverpFedMe.py` | Envelopes de Moreau (NeurIPS 2020) |
| **Ditto** | `serverditto.py` | Personalizacao justa (ICML 2021) |

#### Baseados em Agregacao Personalizada
| Algoritmo | Arquivo | Descricao |
|-----------|---------|-----------|
| **APFL** | `serverapfl.py` | FL personalizado adaptativo (2020) |
| **FedFomo** | `serverfomo.py` | Otimizacao de primeira ordem (ICLR 2021) |
| **FedAMP** | `serveramp.py` | Personalizacao cross-silo (AAAI 2021) |
| **FedPHP** | `serverphp.py` | Modelos privados (ECML PKDD 2021) |
| **APPLE** | `serverapple.py` | Aprendizado de adaptacao (IJCAI 2022) |
| **FedALA** | `serverala.py` | Agregacao local adaptativa (AAAI 2023) |

#### Baseados em Divisao de Modelo
| Algoritmo | Arquivo | Descricao |
|-----------|---------|-----------|
| **FedPer** | `serverper.py` | Camadas de personalizacao (2019) |
| **LG-FedAvg** | `serverlg.py` | Representacoes local/global (2020) |
| **FedRep** | `serverrep.py` | Representacoes compartilhadas (ICML 2021) |
| **FedROD** | `serverrod.py` | Ponte generico/personalizado (ICLR 2022) |
| **FedBABU** | `serverbabu.py` | Representacao melhorada (ICLR 2022) |
| **FedGC** | `servergc.py` | Correcao de gradiente (AAAI 2022) |
| **FedCP** | `servercp.py` | Separacao de features (KDD 2023) |
| **GPFL** | `servergpfl.py` | Features genericas + personalizadas (ICCV 2023) |
| **FedGH** | `servergh.py` | Header global generalizado (ACM MM 2023) |
| **DBE** | `serveravgDBE.py` | Eliminacao de vies de dominio (NeurIPS 2023) |

#### Baseados em Destilacao de Conhecimento
| Algoritmo | Arquivo | Descricao |
|-----------|---------|-----------|
| **FedDistill** | `serverdistill.py` | Destilacao de conhecimento (2020) |
| **FML** | `serverfml.py` | Aprendizado mutuo (2020) |
| **FedKD** | `serverkd.py` | KD eficiente em comunicacao (Nature 2022) |
| **FedProto** | `serverproto.py` | Aprendizado por prototipos (AAAI 2022) |
| **FedPCL** | `serverpcl.py` | Contrastivo pre-treinado (NeurIPS 2022) |
| **FedPAC** | `serverpac.py` | Alinhamento de features (ICLR 2023) |

#### Utilitarios
| Algoritmo | Arquivo | Descricao |
|-----------|---------|-----------|
| **FedMTL** | `servermtl.py` | Multi-task learning (NeurIPS 2017) |
| **FedBN** | `serverbn.py` | Batch normalization (ICLR 2021) |

---

## 4. Modelos de Redes Neurais

### 4.1 Modelos para Classificacao de Imagens

#### MNIST / Fashion-MNIST (28x28 grayscale)
```python
Mclr_Logistic(784, num_classes)      # Regressao logistica convexa
FedAvgCNN(in_features=1, num_classes, dim=1024)  # CNN 4 camadas
DNN(784, 100, num_classes)           # Perceptron multicamadas
```

#### CIFAR-10/100 (32x32 RGB)
```python
Mclr_Logistic(3072, num_classes)     # Regressao logistica convexa
FedAvgCNN(in_features=3, num_classes, dim=1600)  # CNN 4 camadas
DNN(3072, 100, num_classes)          # Perceptron multicamadas
ResNet18, ResNet34                   # Redes residuais profundas
AlexNet                              # Rede convolucional classica
MobileNetV2                          # Arquitetura eficiente para mobile
GoogleNet                            # Modulos inception
```

#### Datasets Especializados
```python
Digit5CNN           # CNN para adaptacao de dominio (3 inputs, 64->128 features)
AmazonMLP           # Embedding para reviews (5000->100->2 classes)
HARCNN              # CNN para reconhecimento de atividades (9 canais)
```

### 4.2 Modelos para Texto/NLP
```python
LSTM(hidden_dim, vocab_size, num_classes)
BiLSTM_TextClassification  # Embedding + LSTM + Atencao
fastText                   # Bag-of-Words com embeddings
TextCNN                    # CNN para texto
TransformerModel           # Encoder com self-attention
```

**Parametros de Texto:**
- vocab_size: 98,635 (AG_News) ou 399,198 (Sogou_News)
- max_len: 200
- emb_dim: 32

### 4.3 Componentes Base
```python
BaseHeadSplit(base, head)  # Divide modelo em backbone + classificador
```

---

## 5. Datasets Suportados

### 5.1 Cenario de Label Skew (14 datasets)

#### Imagens Core
| Dataset | Amostras | Classes | Dimensao |
|---------|----------|---------|----------|
| MNIST | 70K | 10 | 28x28 grayscale |
| EMNIST | Variavel | Variavel | 28x28 grayscale |
| Fashion-MNIST | 70K | 10 | 28x28 grayscale |
| CIFAR-10 | 60K | 10 | 32x32 RGB |
| CIFAR-100 | 60K | 100 | 32x32 RGB |

#### Imagens Fine-grained
| Dataset | Classes | Dimensao |
|---------|---------|----------|
| Tiny-ImageNet | 200 | 64x64 RGB |
| Country-211 | 211 | - |
| Flowers-102 | 102 | - |
| Stanford-Cars | 196 | - |
| GTSRB | 43 | - |

#### Texto
| Dataset | Descricao |
|---------|-----------|
| AG News | Classificacao de noticias |
| Sogou News | Noticias em chines |
| Shakespeare | Texto a nivel de caractere |

### 5.2 Cenario de Feature Shift (3 datasets)

| Dataset | Descricao |
|---------|-----------|
| Amazon Review | Sentimento entre dominios |
| Digit5 | MNIST, SVHN, USPS, Synthetic, MNIST-M |
| DomainNet | Sketch, Infograph, Painting, Real |

### 5.3 Cenario IoT/Real-world (3 datasets)

| Dataset | Clientes | Classes | Descricao |
|---------|----------|---------|-----------|
| Omniglot | 20 | 50 labels | Imagens 964x1050 |
| HAR | 30 | 6 atividades | Human Activity Recognition |
| PAMAP2 | 9 | 12 atividades | Sensores wearable |

### 5.4 Tipos de Particionamento Non-IID

```bash
# IID Balanceado
python generate_mnist.py iid balance -

# IID Desbalanceado
python generate_mnist.py iid - -

# Non-IID Patologico (2 labels por cliente)
python generate_mnist.py noniid - pat

# Non-IID Dirichlet (alpha=0.1)
python generate_mnist.py noniid - dir
```

---

## 6. Configuracoes e Parametros

### 6.1 Argumentos de Linha de Comando

#### Configuracoes Gerais
```bash
-go/--goal              # Identificador do experimento (default: "test")
-dev/--device           # "cpu" ou "cuda" (default: "cuda")
-did/--device_id        # ID do dispositivo GPU (default: "0")
-data/--dataset         # Nome do dataset (default: "Cifar10")
-nb/--num_classes       # Numero de classes (default: 10)
-m/--model              # Tipo de modelo (default: "cnn")
-algo/--algorithm       # Algoritmo FL (default: "FedAvg")
```

#### Parametros de Treinamento
```bash
-lbs/--batch_size              # Batch size local (default: 10)
-lr/--local_learning_rate      # Learning rate do cliente (default: 0.005)
-ld/--learning_rate_decay      # Habilitar decay (default: False)
-ldg/--learning_rate_decay_gamma  # Taxa de decay (default: 0.99)
-gr/--global_rounds            # Total de rounds de comunicacao (default: 20)
-ls/--local_epochs             # Epocas de treino local (default: 1)
```

#### Selecao de Clientes
```bash
-jr/--join_ratio          # Razao de participacao (default: 1.0)
-rjr/--random_join_ratio  # Randomizar participacao (default: False)
-nc/--num_clients         # Total de clientes (default: 20)
```

#### Differential Privacy
```bash
-dp/--privacy             # Habilitar DP (default: False)
-dps/--dp_sigma           # Multiplicador de ruido DP (default: 0.0)
```

#### Avaliacao
```bash
-eg/--eval_gap            # Frequencia de avaliacao (default: 1)
-dlg/--dlg_eval           # Habilitar avaliacao DLG (default: False)
-dlgg/--dlg_gap           # Intervalo de avaliacao DLG (default: 100)
```

#### Cenarios Praticos
```bash
-cdr/--client_drop_rate   # Taxa de dropout de clientes (default: 0.0)
-tsr/--train_slow_rate    # Razao de treinadores lentos (default: 0.0)
-ssr/--send_slow_rate     # Razao de enviadores lentos (default: 0.0)
-ts/--time_select         # Selecao baseada em tempo (default: False)
-tth/--time_threthold     # Timeout em ms (default: 10000)
```

#### Parametros Especificos de Algoritmos
```bash
-bt/--beta                # Parametro beta (regularizacao)
-lam/--lamda              # Parametro lambda
-mu/--mu                  # Parametro mu (FedProx)
-K/--K                    # Passos de personalizacao pFedMe (default: 5)
-M/--M                    # Selecao de modelos FedFomo (default: 5)
-tau/--tau                # Temperatura MOON (default: 1.0)
-et/--eta                 # Parametro eta FedALA (default: 1.0)
-s/--rand_percent         # Porcentagem de camadas FedALA (default: 80)
-p/--layer_idx            # Indice de camada FedALA (default: 2)
```

### 6.2 Configuracao de Dataset (JSON)

```json
{
  "num_clients": 20,
  "num_classes": 10,
  "non_iid": true,
  "balance": false,
  "partition": "dir",
  "alpha": 0.1,
  "batch_size": 10
}
```

---

## 7. Como Executar Experimentos

### 7.1 Configurar Ambiente

```bash
# Criar ambiente conda
conda env create -f env_cuda_latest.yaml

# Ativar ambiente
conda activate fl
```

### 7.2 Gerar Datasets

```bash
cd ./dataset

# MNIST IID balanceado
python generate_mnist.py iid balance -

# CIFAR-10 Non-IID Dirichlet
python generate_cifar10.py noniid - dir

# Fashion-MNIST Non-IID patologico
python generate_FashionMNIST.py noniid - pat
```

### 7.3 Executar Experimento Unico

```bash
cd ./system

# FedAvg com CIFAR-10 (200 rounds)
python main.py -data Cifar10 -m cnn -algo FedAvg -gr 200 -did 0

# FedALA com Differential Privacy
python main.py -data mnist -m cnn -algo FedALA -gr 100 -dp True -dps 0.5

# SCAFFOLD com 50 clientes
python main.py -data Cifar10 -algo SCAFFOLD -nc 50 -gr 100

# FedProx com mu=0.01
python main.py -data Cifar10 -algo FedProx -mu 0.01 -gr 100

# pFedMe com K=5 passos de personalizacao
python main.py -data mnist -algo pFedMe -K 5 -gr 100
```

### 7.4 Executar Multiplos Experimentos (Lote)

```bash
cd ./system
python run_all.py
```

### 7.5 Gerar Visualizacoes

```bash
cd ./system
python plot_results.py
```

---

## 8. Differential Privacy (DP)

### 8.1 Implementacao

A privacidade diferencial e implementada usando a biblioteca **Opacus** do Facebook/Meta.

**Arquivo:** `system/utils/privacy.py`

```python
from opacus import PrivacyEngine
from opacus.accountants import RDPAccountant

def initialize_dp(model, optimizer, data_loader, dp_sigma, accountant):
    """
    Inicializa o PrivacyEngine do Opacus

    Parametros:
    - model: Modelo PyTorch
    - optimizer: Otimizador
    - data_loader: DataLoader de treino
    - dp_sigma: Multiplicador de ruido (sigma)
    - accountant: Contador de privacidade (RDP)
    """
    privacy_engine = PrivacyEngine(accountant=accountant)
    model, optimizer, data_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=dp_sigma,
        max_grad_norm=1.0
    )
    return model, optimizer, data_loader, privacy_engine
```

### 8.2 Parametros de DP

| Parametro | Valor | Descricao |
|-----------|-------|-----------|
| `noise_multiplier` | Variavel (sigma) | Quantidade de ruido gaussiano |
| `max_grad_norm` | 1.0 | Clipping maximo do gradiente |
| `delta` | 1e-5 | Orcamento de privacidade delta |
| `accountant` | RDP | Renyi Differential Privacy |

### 8.3 Niveis de Sigma Testados

| Sigma | Privacidade | Utilidade |
|-------|-------------|-----------|
| 0.0 | Nenhuma (baseline) | Maxima |
| 0.1 | Baixa | Alta |
| 0.5 | Media | Media |
| 1.0 | Alta | Baixa |

### 8.4 Executar com DP

```bash
# FedAvg com sigma=0.5
python main.py -data Cifar10 -algo FedAvg -dp True -dps 0.5 -gr 100

# FedALA com sigma=1.0
python main.py -data mnist -algo FedALA -dp True -dps 1.0 -gr 100
```

---

## 9. Dependencias

### 9.1 Arquivo env_cuda_latest.yaml

```yaml
name: fl
channels:
  - pytorch
  - nvidia
  - defaults
dependencies:
  - pip=22
  - pandas
  - scikit-learn
  - scipy
  - ujson
  - h5py
  - seaborn
  - matplotlib
  - pip:
    - torch==2.0.1
    - torchaudio
    - torchtext
    - torchvision
    - calmsize          # Medicao de memoria
    - memory-profiler
    - opacus            # Differential Privacy
    - portalocker
    - cvxpy             # Otimizacao convexa
```

### 9.2 Principais Bibliotecas

| Biblioteca | Uso |
|------------|-----|
| PyTorch | Framework de deep learning |
| Opacus | Differential Privacy |
| NumPy | Computacao numerica |
| Pandas | Manipulacao de dados |
| scikit-learn | Metricas (accuracy, AUC, F1) |
| h5py | Serializacao HDF5 |
| Matplotlib/Seaborn | Visualizacao |
| cvxpy | Otimizacao convexa |

---

## 10. Classes e Funcoes Principais

### 10.1 Classe Server Base

**Arquivo:** `system/flcore/servers/serverbase.py`

```python
class Server:
    def __init__(self, args, times):
        """Inicializa servidor com configuracoes e numero de execucoes"""

    def set_clients(self, clientObj):
        """Configura clientes para o experimento"""

    def select_slow_clients(self, slow_rate):
        """Seleciona clientes lentos para simulacao"""

    def select_clients(self):
        """Seleciona clientes para participar do round"""

    def send_models(self):
        """Envia modelo global para clientes selecionados"""

    def receive_models(self):
        """Recebe modelos atualizados dos clientes"""

    def aggregate_parameters(self):
        """Agrega parametros dos clientes (FedAvg)"""

    def evaluate(self):
        """Avalia modelo global em dados de teste"""

    def train(self):
        """Loop principal de treinamento federado"""

    def save_results(self):
        """Salva resultados em arquivo HDF5"""

    def save_global_model(self):
        """Salva modelo global treinado"""

    def check_done(self, acc_lss, top_cnt):
        """Verifica criterio de parada (early stopping)"""
```

### 10.2 Classe Client Base

**Arquivo:** `system/flcore/clients/clientbase.py`

```python
class Client:
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        """Inicializa cliente com dados e configuracoes"""

    def load_train_data(self, batch_size):
        """Carrega dados de treino do cliente"""

    def load_test_data(self, batch_size):
        """Carrega dados de teste do cliente"""

    def set_parameters(self, model):
        """Define parametros do modelo local"""

    def clone_model(self, model, target):
        """Clona modelo para outro"""

    def update_parameters(self, model, new_params):
        """Atualiza parametros do modelo"""

    def test_metrics(self):
        """Calcula metricas de teste (accuracy, AUC)"""

    def train(self):
        """Executa treinamento local"""
```

### 10.3 Funcoes de Privacidade

**Arquivo:** `system/utils/privacy.py`

```python
def initialize_dp(model, optimizer, data_loader, dp_sigma, accountant):
    """Inicializa Differential Privacy com Opacus"""

def get_dp_params(privacy_engine):
    """Retorna parametros de privacidade (epsilon, delta)"""
```

### 10.4 Ataque DLG

**Arquivo:** `system/utils/dlg.py`

```python
def DLG(net, origin_grad, target_inputs):
    """
    Deep Leakage from Gradients - Ataque de reconstrucao de dados

    Tenta reconstruir dados de treino a partir dos gradientes
    """

def psnr(original, contrast):
    """
    Peak Signal-to-Noise Ratio

    Mede qualidade da reconstrucao (maior = pior privacidade)
    """
```

### 10.5 Utilitarios de Dados

**Arquivo:** `system/utils/data_utils.py`

```python
def read_data(dataset, idx, is_train):
    """Le dados de um cliente especifico"""

def read_client_data(dataset, idx, is_train):
    """Le dados do cliente para imagens"""

def read_client_data_text(dataset, idx, is_train):
    """Le dados do cliente para texto"""
```

### 10.6 Particionamento de Dados

**Arquivo:** `dataset/utils/dataset_utils.py`

```python
def check(config_path, train_path, test_path, ...):
    """Verifica se dataset ja foi gerado"""

def separate_data(data, num_clients, num_classes, niid, balance, partition):
    """Separa dados entre clientes"""

def split_data(X, y, num_clients, num_classes, niid, balance, partition, class_per_client):
    """Divide dados com diferentes estrategias de particionamento"""

def save_file(config_path, train_path, test_path, train_data, test_data, num_clients):
    """Salva dados particionados em arquivos .npz"""
```

---

## 11. Resultados e Outputs

### 11.1 Estrutura de Resultados

```
/results/
|-- Cifar10_FedALA_com_dp_0.1_0.h5
|-- Cifar10_FedALA_com_dp_0.5_0.h5
|-- Cifar10_FedALA_com_dp_1.0_0.h5
|-- Cifar10_FedALA_sem_dp_0.h5
|-- Cifar10_FedAvg_com_dp_*.h5
|-- Cifar10_SCAFFOLD_com_dp_*.h5
|-- mnist_FedALA_*.h5
|-- mnist_FedAvg_*.h5
|-- mnist_SCAFFOLD_*.h5
+-- resultados 20 rodadas/
```

### 11.2 Formato de Arquivo de Resultados (HDF5)

```python
{
    'rs_test_acc': array,        # Acuracia de teste por round
    'rs_test_auc': array,        # AUC por round
    'rs_train_loss': array,      # Loss de treino por round
    # Metricas adicionais por algoritmo
}
```

### 11.3 Graficos Gerados

| Arquivo | Descricao |
|---------|-----------|
| `grafico_todos_juntos.png` | Comparacao FedAvg, SCAFFOLD, FedALA com/sem DP |
| `grafico_FedAvg.png` | Performance do FedAvg em diferentes niveis de DP |
| `grafico_FedALA.png` | Performance do FedALA em diferentes niveis de DP |
| `grafico_SCAFFOLD.png` | Performance do SCAFFOLD em diferentes niveis de DP |

### 11.4 Experimentos Realizados

| Algoritmo | Dataset | Niveis de DP |
|-----------|---------|--------------|
| FedAvg | CIFAR-10, MNIST | sem_dp, 0.1, 0.5, 1.0 |
| SCAFFOLD | CIFAR-10, MNIST | sem_dp, 0.1, 0.5, 1.0 |
| FedALA | CIFAR-10, MNIST | sem_dp, 0.1, 0.5, 1.0 |

---

## 12. Cenarios Praticos

### 12.1 Dropout de Clientes

```bash
# 20% de dropout de clientes
python main.py -data Cifar10 -algo FedAvg -cdr 0.2 -gr 100
```

### 12.2 Clientes Lentos

```bash
# 30% de treinadores lentos, 20% de enviadores lentos
python main.py -data Cifar10 -algo FedAvg -tsr 0.3 -ssr 0.2 -gr 100
```

### 12.3 Selecao por Tempo

```bash
# Selecao baseada em tempo com timeout de 5000ms
python main.py -data Cifar10 -algo FedAvg -ts True -tth 5000 -gr 100
```

### 12.4 Novos Clientes (Fine-tuning)

```bash
# Avaliar em 5 novos clientes nao vistos
python main.py -data Cifar10 -algo FedALA -nnc 5 -gr 100
```

---

## 13. Estatisticas do Codigo

| Componente | Arquivos | Linhas Estimadas |
|------------|----------|------------------|
| Clientes | 35 | ~5,000 |
| Servidores | 36 | ~5,000 |
| Modelos | 6 | ~1,500+ |
| Utilitarios | 6 | ~500+ |
| Geradores de Dataset | 19 | ~2,000+ |
| Sistema Core | 7 | ~2,000+ |
| **Total** | **111** | **~18,000+** |

---

## Notas Importantes

1. **Reprodutibilidade:** Seeds aleatorias configuradas (`torch.manual_seed(0)`, `np.random.seed(1)`)

2. **Distribuicao de Dados:** Suporta IID, Non-IID patologico (2 labels por cliente) e Non-IID Dirichlet

3. **Parametros Especificos:** Muitos algoritmos tem hiperparametros proprios (K, tau, eta, etc.)

4. **Eficiencia de Memoria GPU:** Otimizado para recursos limitados (testado em RTX 3090)

5. **Arquitetura Flexivel:** Facil extensao com novos algoritmos, modelos e datasets

6. **Metricas de Privacidade:** Inclui avaliacao de ataques DLG e metricas PSNR

---

## Referencias

- Zhang, J., et al. "PFLlib: Personalized Federated Learning Algorithm Library." arXiv:2312.04992 (2023)
- McMahan, B., et al. "Communication-Efficient Learning of Deep Networks from Decentralized Data." AISTATS 2017
- Karimireddy, S.P., et al. "SCAFFOLD: Stochastic Controlled Averaging for Federated Learning." ICML 2020
- Li, T., et al. "Federated Optimization in Heterogeneous Networks." MLSys 2020
- Abadi, M., et al. "Deep Learning with Differential Privacy." CCS 2016

---

*Documentacao gerada automaticamente em 2026-03-09*
