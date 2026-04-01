# Relatório do Projeto PFLlib-DP

## Visão Geral

**PFLlib-DP** é uma biblioteca abrangente de **Aprendizado Federado Personalizado (pFL) com suporte a Privacidade Diferencial**. É uma extensão do PFLlib original (https://github.com/TsingZ0/PFLlib) por Zhang et al. (2023), publicado em arXiv:2312.04992.

### Características Principais
- Licença: GNU General Public License v2
- Foco: Pesquisa e educação em aprendizado federado
- Eficiência: Suporta 500 clientes em uma única RTX 3090 com apenas 5.08GB de memória GPU

---

## Estrutura do Projeto

```
PFLlib-DP/
├── README.md                          # Documentação principal
├── DOCUMENTACAO_COMPLETA.md           # Documentação completa em português
├── ANALISE_PFLIBDP.md                 # Análise detalhada
├── LICENSE                            # Licença GNU GPL v2
├── env_cuda_latest.yaml               # Configuração do ambiente Conda
├── structure.png                      # Diagrama de arquitetura
│
├── dataset/                           # Geração e gestão de datasets
│   ├── generate_*.py                  # 19 scripts de geração de datasets
│   ├── utils/                         # Utilitários de particionamento
│   └── [datasets]/                    # Datasets baixados (.npz)
│
├── system/                            # Sistema principal de FL
│   ├── main.py                        # Ponto de entrada (548 linhas)
│   ├── run_all.py                     # Executor de experimentos em lote
│   ├── plot_results.py                # Visualização de resultados
│   ├── flcore/                        # Implementação core do FL
│   │   ├── clients/                   # 35 implementações de clientes
│   │   ├── servers/                   # 36 implementações de servidores
│   │   ├── trainmodel/                # 6 arquivos de modelos neurais
│   │   └── optimizers/                # Otimizadores federados
│   ├── utils/                         # Utilitários externos
│   └── models/                        # Armazenamento de modelos treinados
│
├── results/                           # Saídas de experimentos
└── graficos/                          # Gráficos gerados
```

---

## Componentes Principais

### 1. Algoritmos Implementados (35 Total)

#### Aprendizado Federado Tradicional (8 algoritmos)
| Algoritmo | Descrição |
|-----------|-----------|
| FedAvg | Média Federada (baseline) |
| SCAFFOLD | Média Controlada Estocástica |
| FedProx | Otimização Federada Proximal |
| FedDyn | Regularização Dinâmica |
| MOON | Aprendizado Contrastivo de Modelos |
| FedGen | Destilação de Conhecimento |
| FedNTD | Destilação Not-True |
| Local | Treinamento apenas local |

#### Aprendizado Federado Personalizado (27 algoritmos)
| Categoria | Algoritmos |
|-----------|------------|
| Meta-learning | Per-FedAvg |
| Regularização | pFedMe, Ditto, FedPHP |
| Agregação personalizada | APFL, FedFomo, FedAMP, APPLE, FedALA |
| Divisão de modelo | FedPer, LG-FedAvg, FedRep, FedRoD, FedBABU, FedGC, FedCP, GPFL, FedGH, DBE |
| Destilação de conhecimento | FedDistill, FML, FedKD, FedProto, FedPCL, FedPAC |
| Direto | FedBN, FedMTL |

### 2. Arquiteturas de Redes Neurais

| Modelo | Arquivo | Descrição |
|--------|---------|-----------|
| Mclr_Logistic | models.py | Modelo convexo |
| FedAvgCNN | models.py | CNN de 4 camadas |
| DNN | models.py | Redes densas multicamadas |
| ResNet | resnet.py | ResNet18, ResNet34, ResNet10 |
| AlexNet | alexnet.py | Arquitetura AlexNet padrão |
| MobileNetV2 | mobilenet_v2.py | Rede leve para mobile |
| BiLSTM | bilstm.py | Processamento de sequências |
| Transformer | transformer.py | Modelos baseados em atenção |

### 3. Datasets Suportados (19 Total)

| Categoria | Datasets |
|-----------|----------|
| Imagens | MNIST, Fashion-MNIST, EMNIST, CIFAR-10, CIFAR-100, Tiny-ImageNet, Country211, Flowers102, GTSRB, Stanford Cars |
| Texto | AG News, Sogou News, Shakespeare |
| Adaptação de Domínio | Amazon Review, Digit5, DomainNet |
| IoT/Mundo Real | Omniglot, HAR, PAMAP2 |

#### Cenários de Distribuição de Dados
- **IID**: Distribuição balanceada
- **Non-IID Patológico**: Cada cliente possui subconjunto de labels
- **Non-IID Dirichlet**: Distribuição realista usando parâmetro α

---

## Stack Tecnológico

### Framework Principal
| Tecnologia | Versão | Propósito |
|------------|--------|-----------|
| PyTorch | 2.0.1 | Framework de deep learning |
| Python | 3.10+ | Linguagem de programação |
| NumPy/SciPy | - | Computação numérica |
| Pandas | - | Manipulação de dados |

### Privacidade
| Biblioteca | Propósito |
|------------|-----------|
| Opacus | Implementação de Privacidade Diferencial |
| cvxpy | Otimização convexa (orçamentos DP) |

### Utilitários
| Biblioteca | Propósito |
|------------|-----------|
| h5py | Formato de arquivo HDF5 |
| scikit-learn | Métricas de ML |
| matplotlib/seaborn | Visualização |
| memory-profiler | Monitoramento de memória |

---

## Funcionalidades de Privacidade Diferencial

O PFLlib-DP integra mecanismos de privacidade usando a biblioteca **Opacus**:

| Funcionalidade | Descrição |
|----------------|-----------|
| DP-SGD | Clipping de gradientes + ruído Gaussiano |
| Rastreamento de Budget | Monitoramento de Epsilon e Delta |
| Trade-off Privacidade-Acurácia | Níveis de ruído ajustáveis (dp_sigma) |
| Avaliação de Ataque DLG | Testa vulnerabilidade a ataques de inversão de gradientes |
| Métricas PSNR | Mede qualidade de preservação de privacidade |

### Parâmetros de Privacidade
```
--privacy          # Habilitar/desabilitar DP
--dp_sigma         # Escala de ruído (maior = mais privacidade)
--clip_norm        # Limiar de clipping de gradientes
--num_dps          # Parâmetro de composição
```

---

## Fluxo de Execução

```
main.py (ponto de entrada)
        ↓
Parsear argumentos (algoritmo, dataset, modelo, params de privacidade)
        ↓
Inicializar dataset (carregar ou gerar se necessário)
        ↓
Criar instância do Servidor (ex: FedAvgServer)
        ↓
Criar Clientes (carregar partições de dados locais)
        ↓
Loop de treinamento global (rodadas):
    ├─ Enviar modelo global para clientes selecionados
    ├─ Clientes treinam localmente por K épocas
    ├─ Clientes enviam modelos atualizados
    ├─ Servidor agrega atualizações recebidas
    ├─ Avaliar no conjunto de teste
    └─ Repetir para próxima rodada
        ↓
Salvar resultados (acurácia, perda, métricas de privacidade)
```

---

## Estatísticas do Código

| Métrica | Valor |
|---------|-------|
| Total de Arquivos Python | 116 |
| Total de Linhas de Código | ~18,000+ |
| Implementações de Clientes | 35 arquivos (~5,000 linhas) |
| Implementações de Servidores | 36 arquivos (~5,000 linhas) |
| Geradores de Dataset | 19 arquivos (~2,000+ linhas) |
| Definições de Modelos | ~1,500+ linhas |
| Utilitários | ~500+ linhas |
| Documentação | 3 arquivos MD principais (107 KB) |

---

## Módulos Utilitários

| Módulo | Propósito | Funções Principais |
|--------|-----------|-------------------|
| data_utils.py | Carregamento de dados | `read_client_data()` |
| dlg.py | Ataques de privacidade | Simulação Deep Leakage from Gradients |
| privacy.py | Privacidade Diferencial | Integração com Opacus para DP-SGD |
| mem_utils.py | Profiling de memória | Rastreamento de uso de memória GPU |
| result_utils.py | Agregação de resultados | Computação de estatísticas |
| ALA.py | Agregação adaptativa | Pesos de agregação local |

---

## Configuração do Ambiente

O arquivo `env_cuda_latest.yaml` define o ambiente Conda:

```yaml
name: fl
channels:
  - pytorch
  - nvidia
  - defaults
dependencies:
  - PyTorch 2.0.1, TorchVision, TorchAudio, TorchText
  - Opacus (Privacidade Diferencial)
  - Ferramentas de dados: pandas, h5py, ujson
  - Visualização: matplotlib, seaborn
  - Ferramentas ML: scikit-learn, scipy
  - Ferramentas de memória: memory-profiler, calmsize
  - Utilitários: portalocker, cvxpy
```

### Instalação
```bash
conda env create -f env_cuda_latest.yaml
conda activate fl
```

---

## Extensibilidade

A arquitetura suporta fácil extensão:

1. **Adicionar Novos Algoritmos**: Herdar das classes base `Client` e `Server`
2. **Adicionar Novos Datasets**: Criar script `generate_[dataset].py` usando utilitários
3. **Adicionar Novos Modelos**: Adicionar a `system/flcore/trainmodel/models.py`
4. **Adicionar Novos Otimizadores**: Estender `fedoptimizer.py`

---

## Funcionalidades Notáveis

- **Suporte a Dados Non-IID**: Lida efetivamente com heterogeneidade estatística
- **Eficiência de Memória GPU**: Gerencia 500 clientes em uma única GPU
- **Cenários Práticos**: Dropout de clientes, treinadores lentos, atrasos de rede
- **Avaliação Abrangente**: Rastreia acurácia, perda, privacidade, memória, tempo
- **Ataques de Privacidade**: Simulação de ataque DLG integrada
- **Agregação de Resultados**: Computação automática de estatísticas
- **Processamento em Lote**: `run_all.py` para executar múltiplos experimentos

---

## Exemplo de Uso

### Execução Básica
```bash
cd system
python main.py -data Cifar10 -algo FedAvg -m cnn -gr 100 -nc 20 -nb 10
```

### Com Privacidade Diferencial
```bash
python main.py -data Cifar10 -algo FedAvg -m cnn -gr 100 -nc 20 \
    --privacy --dp_sigma 0.5 --clip_norm 1.0
```

### Parâmetros Principais
| Parâmetro | Descrição |
|-----------|-----------|
| -data | Dataset a usar |
| -algo | Algoritmo de FL |
| -m | Modelo de rede neural |
| -gr | Número de rodadas globais |
| -nc | Número de clientes |
| -nb | Número de batches |
| --privacy | Habilitar privacidade diferencial |
| --dp_sigma | Escala de ruído para DP |

---

## Contexto de Pesquisa

Este codebase é orientado para pesquisa, projetado para:
- Benchmarking de algoritmos de FL
- Estudo de personalização em FL
- Avaliação de mecanismos de preservação de privacidade
- Ensino de conceitos de aprendizado federado
- Comparação de abordagens tradicionais vs. personalizadas de FL

O codebase referencia artigos revisados por pares de conferências de primeira linha (AISTATS, ICML, NeurIPS, CVPR, ICCV, IJCAI, AAAI).

---

## Referências

- Zhang et al. (2023). "PFLlib: Personalized Federated Learning Algorithm Library." arXiv:2312.04992
- Repositório Original: https://github.com/TsingZ0/PFLlib

---

*Relatório gerado em: 2026-03-23*
