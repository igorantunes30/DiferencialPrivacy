# Análise Completa do PFLlib-DP

## Sumário

1. [Visão Geral](#1-visão-geral)
2. [Arquitetura e Estrutura](#2-arquitetura-e-estrutura)
3. [Componentes Principais](#3-componentes-principais)
4. [Algoritmos Implementados](#4-algoritmos-implementados)
5. [Modelos Neurais](#5-modelos-neurais)
6. [Datasets Suportados](#6-datasets-suportados)
7. [Privacidade Diferencial](#7-privacidade-diferencial)
8. [Gradient Clipping](#8-gradient-clipping)
9. [Orçamento de Privacidade](#9-orçamento-de-privacidade)
10. [Níveis de Privacidade](#10-níveis-de-privacidade)
11. [Divergência de Gradiente](#11-divergência-de-gradiente)
12. [Dados IID vs Não-IID](#12-dados-iid-vs-não-iid)
13. [Fluxo de Execução](#13-fluxo-de-execução)
14. [Configuração e Dependências](#14-configuração-e-dependências)
15. [Exemplos de Uso](#15-exemplos-de-uso)

---

## 1. Visão Geral

### O que é PFLlib-DP?

**PFLlib-DP** (Personalized Federated Learning Library with Differential Privacy) é uma biblioteca Python abrangente para simulação e implementação de algoritmos de **Aprendizado Federado (FL)**. É uma extensão do [PFLlib](https://github.com/TsingZ0/PFLlib) com suporte a **Privacidade Diferencial (DP)** via biblioteca Opacus.

### Propósito Principal

- Implementação de 35+ algoritmos de aprendizado federado (tradicional e personalizado)
- Suporte a 19 datasets diversos (imagem, texto, IoT)
- Integração de mecanismos de privacidade diferencial
- Ferramentas de avaliação de privacidade (ataques DLG, métricas PSNR)
- Plataforma educacional e de pesquisa para estudos de FL

### Estatísticas do Código

| Métrica | Valor |
|---------|-------|
| Total de arquivos Python | 116 |
| Total de linhas de código | ~18.000+ |
| Implementações de clientes | 35 arquivos (~5.000 linhas) |
| Implementações de servidores | 36 arquivos (~5.000 linhas) |
| Modelos neurais | ~1.500+ linhas |
| Utilitários | ~500+ linhas |
| Geradores de dataset | 19 arquivos (~2.000+ linhas) |

---

## 2. Arquitetura e Estrutura

### Modelo Arquitetural

A biblioteca segue o modelo **cliente-servidor centralizado** típico de sistemas federados:

- **Servidor Central**: Coordena com múltiplos clientes distribuídos
- **Atualizações Pull-based**: Servidor envia modelos → Clientes treinam localmente → Clientes enviam atualizações
- **Estratégia de Agregação**: Servidor agrega modelos recebidos (tipicamente média ponderada)

### Estrutura de Diretórios

```
PFLlib-DP/
├── dataset/                     # Geração e gestão de dados
│   ├── generate_*.py            # Scripts de geração (19 datasets)
│   └── utils/
│       └── dataset_utils.py     # Utilitários de particionamento
│
├── system/                      # Sistema central de FL
│   ├── main.py                  # Ponto de entrada (548 linhas)
│   ├── flcore/                  # Núcleo do aprendizado federado
│   │   ├── clients/             # 35 implementações de clientes
│   │   ├── servers/             # 36 implementações de servidores
│   │   ├── trainmodel/          # Modelos neurais (6 arquivos)
│   │   ├── optimizers/          # Otimizadores federados
│   │   └── utils/               # Privacidade, ataques DLG, carregamento
│   └── utils/                   # Processamento de resultados
│
└── results/                     # Saídas dos experimentos
```

---

## 3. Componentes Principais

### 3.1 Classe Base do Servidor (`serverbase.py`)

Responsabilidades (~400 linhas):
- Gerencia modelo global e rodadas federadas
- Seleciona clientes participantes por rodada
- Distribui modelos e agrega atualizações
- Avalia performance do modelo
- Rastreia orçamento de privacidade e custos de tempo

**Métodos principais:**
```python
send_models()           # Envia modelo global aos clientes
receive_models()        # Recebe atualizações dos clientes
aggregate_parameters()  # Agrega parâmetros (FedAvg, etc.)
train()                 # Loop principal de treinamento
evaluate()              # Avalia modelo em dados de teste
```

### 3.2 Classe Base do Cliente (`clientbase.py`)

Responsabilidades (~200 linhas):
- Executa treinamento local nos dados do cliente
- Gerencia parâmetros do modelo local
- Calcula métricas de teste (acurácia, AUC)
- Manipula rastreamento de Batch Normalization
- Suporta wrapping de privacidade diferencial

**Métodos principais:**
```python
train()              # Treinamento local
test_metrics()       # Calcula métricas de avaliação
load_train_data()    # Carrega dados de treino
load_test_data()     # Carrega dados de teste
```

### 3.3 Componentes de Privacidade

| Módulo | Propósito |
|--------|-----------|
| `privacy.py` | Inicialização DP, wrapping Opacus, accounting RDP |
| `dlg.py` | Ataques Deep Leakage from Gradients, métricas PSNR |

### 3.4 Utilitários

| Módulo | Propósito |
|--------|-----------|
| `data_utils.py` | Carrega dados de clientes de arquivos .npz |
| `mem_utils.py` | Monitoramento de memória GPU |
| `result_utils.py` | Agregação de resultados de múltiplas execuções |
| `ALA.py` | Funções auxiliares para Adaptive Local Aggregation |

---

## 4. Algoritmos Implementados

### 4.1 Aprendizado Federado Tradicional (tFL) - 8 algoritmos

| Algoritmo | Tipo | Descrição |
|-----------|------|-----------|
| **FedAvg** | Baseline | Média federada padrão |
| **SCAFFOLD** | Correção de Atualização | Reduz drift de heterogeneidade estatística |
| **FedProx** | Regularização | Termo proximal para otimização não-convexa |
| **FedDyn** | Regularização | Regularização dinâmica |
| **MOON** | Model-Splitting | Aprendizado contrastivo entre modelos |
| **FedGen** | Destilação de Conhecimento | Destilação data-free |
| **FedNTD** | Destilação de Conhecimento | Preservação not-true distillation |
| **Local** | Baseline | Treinamento puramente local (sem federação) |

### 4.2 Aprendizado Federado Personalizado (pFL) - 27 algoritmos

Organizados por técnica:

**Meta-learning:**
- Per-FedAvg

**Regularização:**
- pFedMe, Ditto

**Agregação Personalizada:**
- APFL, FedFomo, FedAMP, FedPHP, APPLE, FedALA

**Model-Splitting:**
- FedPer, LG-FedAvg, FedRep, FedROD, FedBABU, FedGC, FedCP, GPFL, FedGH, DBE

**Destilação de Conhecimento:**
- FedDistill, FML, FedKD, FedProto, FedPCL, FedPAC

**Utilidade:**
- FedMTL, FedBN

---

## 5. Modelos Neurais

### 5.1 Classificação de Imagens

| Modelo | Descrição |
|--------|-----------|
| `Mclr_Logistic()` | Baseline convexa (regressão logística) |
| `FedAvgCNN()` | Rede convolucional de 4 camadas |
| `DNN()` | Perceptron multicamadas (não-convexo) |
| `HARCNN()` | CNN para Human Activity Recognition |
| `Digit5CNN()` | CNN para adaptação de domínio |
| ResNet10/18/34 | Redes residuais (torchvision) |
| AlexNet | Arquitetura clássica |
| GoogleNet | Inception architecture |
| MobileNetV2 | Rede leve para dispositivos móveis |

### 5.2 Classificação de Texto/NLP

| Modelo | Descrição |
|--------|-----------|
| `LSTMNet()` | Classificador baseado em LSTM |
| `BiLSTM_TextClassification()` | LSTM bidirecional com atenção |
| `fastText()` | Bag-of-words com embeddings |
| `TextCNN()` | CNN para texto |
| `TransformerModel()` | Encoder Transformer com self-attention |

### 5.3 Modelos Especializados

| Modelo | Caso de Uso |
|--------|-------------|
| `AmazonMLP()` | Análise de sentimento Amazon Review |

---

## 6. Datasets Suportados

### 6.1 Cenário Label Skew (14 datasets)

**Imagem:**
- MNIST, EMNIST, Fashion-MNIST
- CIFAR-10, CIFAR-100
- Tiny-ImageNet, Country-211
- Flowers-102, GTSRB, Stanford-Cars

**Texto:**
- AG News, Sogou News, Shakespeare

### 6.2 Cenário Feature Shift (3 datasets)

- Amazon Review
- Digit5 (5 domínios)
- DomainNet

### 6.3 Cenário IoT/Real-world (3 datasets)

| Dataset | Clientes |
|---------|----------|
| Omniglot | 20 |
| HAR | 30 |
| PAMAP2 | 9 |

---

## 7. Privacidade Diferencial

### 7.1 O que é Privacidade Diferencial?

Privacidade Diferencial (DP) é uma estrutura matemática que fornece garantias formais de que a participação de um indivíduo em um dataset não pode ser inferida a partir das saídas do modelo.

### 7.2 Implementação no PFLlib-DP

A biblioteca usa **Opacus** (Meta/Facebook) para implementar DP:

```python
# privacy.py
from opacus import PrivacyEngine

MAX_GRAD_NORM = 1.0
DELTA = 1e-5

def initialize_dp(model, optimizer, data_loader, dp_sigma, accountant=None):
    privacy_engine = PrivacyEngine(accountant="rdp")

    model, optimizer, data_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=data_loader,
        noise_multiplier=dp_sigma,
        max_grad_norm=MAX_GRAD_NORM,
    )
    return model, optimizer, data_loader, privacy_engine
```

### 7.3 Mecanismo DP-SGD

O treinamento com DP segue o algoritmo DP-SGD:

1. **Clipping de Gradientes**: Limita a norma do gradiente de cada amostra
2. **Adição de Ruído**: Adiciona ruído Gaussiano aos gradientes agregados
3. **Accounting**: Rastreia o orçamento de privacidade consumido

```
Para cada batch:
  1. Calcular gradiente por amostra
  2. Clipar gradientes: g_i = g_i * min(1, C/||g_i||)
  3. Agregar: g = (1/n) * Σ g_i
  4. Adicionar ruído: g̃ = g + N(0, σ²C²/n²)
  5. Atualizar modelo: θ = θ - η * g̃
```

### 7.4 Ruído Estático

No PFLlib-DP, o ruído é **estático** (valor fixo definido pelo usuário):

```python
# main.py
parser.add_argument('-dps', "--dp_sigma", type=float, default=0.0)

# Usado diretamente sem mudanças durante o treinamento
noise_multiplier = dp_sigma  # Valor fixo em todas as rodadas
```

**Limitações da abordagem estática:**

| Abordagem | Ruído | ε (epsilon) | Problema |
|-----------|-------|-------------|----------|
| **Estático** (atual) | σ = constante | Acumula linearmente | Pode gastar orçamento rápido demais |
| **Adaptativo** (ideal) | σ varia por rodada | Controlado | Melhor trade-off privacidade/utilidade |

**Alternativas possíveis:**
- Ruído decrescente: `sigma_t = sigma_inicial / sqrt(rodada)`
- Orçamento-alvo: Calcula σ para atingir ε desejado em N rodadas
- Adaptive Clipping: Ajusta `max_grad_norm` dinamicamente

---

## 8. Gradient Clipping

### 8.1 O que é Gradient Clipping?

**Clipping** é uma técnica que **limita a magnitude dos gradientes** durante o treinamento. É essencial para Privacidade Diferencial.

### 8.2 Como Funciona

1. Calcula-se a norma do gradiente de cada amostra
2. Se a norma exceder um limite (`max_grad_norm`), o gradiente é **redimensionado**
3. Depois, adiciona-se **ruído gaussiano** aos gradientes recortados

```python
# Fórmula do clipping
g_clipped = g * min(1, C / ||g||)

# Onde:
# g = gradiente original
# C = max_grad_norm (1.0 no PFLlib-DP)
# ||g|| = norma L2 do gradiente
```

### 8.3 Por que é Necessário?

| Sem Clipping | Com Clipping |
|--------------|--------------|
| Gradientes podem ter magnitude arbitrária | Gradientes têm magnitude limitada |
| Uma amostra pode dominar a atualização | Contribuição de cada amostra é limitada |
| Impossível garantir privacidade | Permite calcular "sensibilidade" para DP |

### 8.4 Intuição

O clipping garante que **nenhuma amostra individual** tenha influência excessiva no modelo:

- **Sensibilidade limitada** = quantidade conhecida de ruído necessária
- **Privacidade garantida** = mesmo removendo uma amostra, o resultado é similar

### 8.5 Trade-off

| Clip | Efeito |
|------|--------|
| Muito baixo | Perde informação dos gradientes → convergência lenta |
| Muito alto | Precisa de mais ruído para mesma privacidade → utilidade reduzida |

O valor `max_grad_norm = 1.0` usado no PFLlib-DP é um padrão comum na literatura.

---

## 9. Orçamento de Privacidade

### 9.1 O que é?

O **orçamento de privacidade** é representado pelo parâmetro **ε (epsilon)** e quantifica **quanta privacidade é "gasta"** durante o treinamento.

### 9.2 Analogia

Pense como um orçamento financeiro:
- Você tem uma quantia limitada de "privacidade" para gastar
- Cada operação no modelo (cada época, cada query) **consome** parte desse orçamento
- Quando acaba, não há mais garantias de privacidade

### 9.3 Interpretação de ε

| Valor de ε | Privacidade | Utilidade | Interpretação |
|------------|-------------|-----------|---------------|
| ε → 0 | Máxima | Muito baixa | Quase nenhuma informação vaza |
| ε ≈ 1 | Forte | Razoável | Atacante tem ~2.7x mais chance de distinguir |
| ε ≈ 10 | Fraca | Alta | Garantias limitadas |
| ε → ∞ | Nenhuma | Máxima | Sem proteção |

### 9.4 Acumulação no PFLlib-DP

```
Rodada 1: ε = 0.5
Rodada 2: ε = 0.9   (acumulou)
Rodada 3: ε = 1.2   (acumulou)
...
Rodada N: ε = 8.0   (orçamento total gasto)
```

O código rastreia via **RDP (Rényi Differential Privacy)** accounting:

```python
# Em privacy.py
epsilon = privacy_engine.get_epsilon(delta=1e-5)
```

### 9.5 Fatores que Afetam o Consumo

| Fator | Maior consumo de ε |
|-------|-------------------|
| Mais épocas/rodadas | ↑ |
| Menor ruído (dp_sigma baixo) | ↑ |
| Maior batch size | ↓ |
| Subsampling (usar só parte dos dados) | ↓ |

### 9.6 Trade-off Fundamental

```
Mais privacidade (ε baixo) ←→ Melhor acurácia (ε alto)
```

O desafio em DP é encontrar o equilíbrio onde o modelo é **útil** mas ainda oferece **garantias de privacidade** aceitáveis.

---

## 10. Níveis de Privacidade

### 10.1 Nível de Registro (Record-Level DP)

Protege **cada amostra individual** dentro de um cliente.

```
Cliente A tem 100 imagens:
  - Imagem 1: foto do rosto de João  ← protegida individualmente
  - Imagem 2: foto do rosto de Maria ← protegida individualmente
  - ...
```

**Garantia**: Um atacante não consegue saber se uma **amostra específica** foi usada no treinamento.

### 10.2 Nível de Cliente (Client-Level DP)

Protege **todos os dados de um cliente inteiro**.

```
Cliente A (hospital): 10.000 pacientes  ← todo o hospital protegido
Cliente B (hospital): 8.000 pacientes   ← todo o hospital protegido
```

**Garantia**: Um atacante não consegue saber se um **cliente específico** participou do treinamento.

### 10.3 Comparação

| Aspecto | Record-Level | Client-Level |
|---------|--------------|--------------|
| **Unidade protegida** | 1 amostra | 1 cliente (todas as amostras) |
| **Ruído necessário** | Menor | Muito maior |
| **Utilidade do modelo** | Maior | Menor |
| **Caso de uso** | Dados sensíveis por registro | Participação do cliente é sensível |
| **Implementação** | Opacus padrão (PFLlib-DP) | Clip na atualização do cliente |

### 10.4 Exemplo Prático

```
Cenário: Hospitais treinando modelo de diagnóstico

Record-Level:
  - Protege cada paciente individual
  - Hospital A participou? Pode ser revelado
  - Paciente X estava nos dados? NÃO pode ser revelado

Client-Level:
  - Protege o hospital inteiro
  - Hospital A participou? NÃO pode ser revelado
  - Mais ruído necessário (agrega milhares de registros)
```

### 10.5 Implementação no PFLlib-DP

O código usa **Record-Level DP** (via Opacus):

```python
# privacy.py - clipping por amostra
privacy_engine.make_private(
    max_grad_norm=1.0,      # clip por AMOSTRA
    noise_multiplier=sigma  # ruído por AMOSTRA
)
```

Para **Client-Level DP**, seria necessário:
```python
# Clip na atualização do CLIENTE inteiro (não implementado)
update_cliente = modelo_local - modelo_global
update_clipped = clip(update_cliente, max_norm=S)
update_com_ruido = update_clipped + Gaussiano(0, σ²S²)
```

### 10.6 Qual Escolher?

| Cenário | Recomendação |
|---------|--------------|
| Dados médicos individuais | Record-Level |
| Participação do cliente é sensível | Client-Level |
| Poucos dados por cliente | Client-Level (mais prático) |
| Muitos dados por cliente | Record-Level (melhor utilidade) |

---

## 11. Divergência de Gradiente

### 11.1 O que é?

No contexto de **Federated Learning**, a divergência de gradiente (também chamada de **Client Drift**) ocorre quando os **gradientes dos clientes apontam para direções diferentes**, dificultando a convergência do modelo global.

### 11.2 Causa Principal: Dados Não-IID

```
Cliente 1: só tem imagens de gatos     → gradiente aponta para "gato"
Cliente 2: só tem imagens de cães      → gradiente aponta para "cão"
Cliente 3: só tem imagens de pássaros  → gradiente aponta para "pássaro"

Servidor: média dos gradientes = direção confusa
```

### 11.3 Visualização

```
                    Ótimo Global
                         ★
                        /|\
                       / | \
            Cliente 1 ←  |  → Cliente 2
              (gatos)    |    (cães)
                         ↓
                    Cliente 3
                    (pássaros)

Cada cliente "puxa" o modelo para seu ótimo local
```

### 11.4 Impacto no FedAvg

| Cenário | Convergência | Problema |
|---------|--------------|----------|
| Dados IID | Rápida, estável | Nenhum |
| Dados Não-IID | Lenta, instável | Gradientes divergem |
| Muitas épocas locais | Pior | Clientes "esquecem" modelo global |

### 11.5 Algoritmos que Tratam Divergência

| Algoritmo | Estratégia |
|-----------|------------|
| **FedProx** | Adiciona termo de regularização para manter cliente próximo do global |
| **SCAFFOLD** | Usa variáveis de controle para corrigir drift |
| **FedDyn** | Regularização dinâmica |
| **MOON** | Aprendizado contrastivo entre modelos |

### 11.6 Exemplo no Código (FedProx)

```python
# clientprox.py - penaliza desvio do modelo global
for param, global_param in zip(model.parameters(), global_model.parameters()):
    loss += (mu / 2) * torch.norm(param - global_param) ** 2
    #        ↑ força o cliente a não divergir muito
```

### 11.7 Relação com Privacidade Diferencial

O **ruído do DP** pode **piorar** a divergência:
- Gradientes já estão "puxando" em direções diferentes
- Adicionar ruído aumenta ainda mais a variância
- Resultado: convergência ainda mais difícil

Por isso, combinar DP com algoritmos como SCAFFOLD ou FedProx pode ajudar a estabilizar o treinamento.

---

## 12. Dados IID vs Não-IID

### 12.1 Definições

**IID (Independent and Identically Distributed):**
- Dados de todos os clientes vêm da mesma distribuição
- Cada cliente tem amostra representativa de todas as classes

**Não-IID (Non-IID):**
- Dados dos clientes têm distribuições diferentes
- Cada cliente pode ter apenas algumas classes ou distribuições enviesadas

### 12.2 Suporte no PFLlib-DP

A aplicação permite **escolher** entre dados IID e Não-IID ao gerar os datasets:

```bash
python generate_cifar10.py noniid - dir
#                          ↑      ↑  ↑
#                          │      │  └── Método de partição (dir = Dirichlet)
#                          │      └───── Balance (- = não balanceado)
#                          └──────────── IID ou NONIID
```

### 12.3 Métodos de Partição Não-IID

| Método | Argumento | Descrição |
|--------|-----------|-----------|
| **Pathological (pat)** | `pat` | Cada cliente recebe apenas N classes fixas (ex: só 2 classes) |
| **Dirichlet (dir)** | `dir` | Distribuição probabilística controlada por α |

### 12.4 Parâmetro Alpha (α) - Dirichlet

```python
alpha = 0.1  # definido em dataset_utils.py
```

| Valor de α | Heterogeneidade | Distribuição |
|------------|-----------------|--------------|
| α → 0 | Máxima (Não-IID extremo) | Cada cliente tem ~1 classe |
| α = 0.1 | Alta (padrão) | Clientes têm poucas classes dominantes |
| α = 1.0 | Moderada | Distribuição mais uniforme |
| α → ∞ | Nenhuma (IID) | Todas classes igualmente distribuídas |

### 12.5 Visualização

```
α = 0.1 (Não-IID - padrão do PFLlib-DP):

Cliente 0: ████████░░  Classes: [0, 3]      (80% classe 0)
Cliente 1: ░░████████  Classes: [5, 7, 9]   (70% classe 7)
Cliente 2: ██████░░░░  Classes: [1, 2]      (60% classe 1)
...

α = 10 (quase IID):

Cliente 0: ██████████  Classes: [0-9]  (10% cada)
Cliente 1: ██████████  Classes: [0-9]  (10% cada)
Cliente 2: ██████████  Classes: [0-9]  (10% cada)
```

### 12.6 Código Relevante (dataset_utils.py)

```python
# Se IID, todos clientes têm todas classes
if not niid:
    partition = 'pat'
    class_per_client = num_classes  # todas as classes

# Partição Dirichlet para Não-IID
elif partition == "dir":
    proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
    # Distribui dados de forma heterogênea
```

### 12.7 Comandos de Geração

| Configuração | Comando |
|--------------|---------|
| **IID** | `python generate_*.py iid - -` |
| **Não-IID Pathological** | `python generate_*.py noniid - pat` |
| **Não-IID Dirichlet (α=0.1)** | `python generate_*.py noniid - dir` |

O **padrão usado em pesquisas** é Não-IID com Dirichlet α=0.1, que simula cenários realistas onde cada cliente tem dados enviesados.

---

## 13. Fluxo de Execução

### 13.1 Fase de Inicialização (main.py)

```
1. Parse argumentos de linha de comando (dataset, algoritmo, modelo, hiperparâmetros)
2. Define seeds aleatórias para reprodutibilidade
3. Instancia modelo baseado no tipo dataset/modelo
4. Seleciona algoritmo e wrappa modelo se necessário (ex: BaseHeadSplit)
5. Cria instância do servidor com algoritmo selecionado
```

### 13.2 Loop de Treinamento (Server.train())

```
Para cada rodada (0 até global_rounds):
  1. Selecionar clientes para esta rodada
  2. Enviar modelo global aos clientes selecionados
  3. Para cada cliente (sequencial ou paralelo):
     - Carregar dados de treino locais
     - Épocas locais de treinamento SGD (com DP se habilitado)
     - Calcular atualizações locais
     - Enviar atualizações de volta ao servidor
  4. [Opcional] Avaliar modelo global em dados de teste
  5. [Opcional] Simulação de ataque DLG para avaliação de privacidade
  6. Agregar atualizações dos clientes → Novo modelo global
  7. [Opcional] Rastrear orçamento de privacidade (epsilon)
  8. Imprimir estatísticas da rodada
```

### 13.3 Treinamento do Cliente (Client.train())

```
1. Carregar dados de treino locais como batches
2. Se DP habilitado:
   - Wrapper modelo com PrivacyEngine
   - Definir noise_multiplier = dp_sigma
3. Para cada época local:
   - Para cada batch:
     - Forward pass
     - Calcular loss
     - Backward pass (com clipping de gradiente se DP)
     - Passo do otimizador
4. Se DP habilitado:
   - Recuperar valores epsilon e delta
   - Restaurar modelo original
5. Atualizar rastreamento de custo de tempo
```

### 13.4 Agregação (Server.aggregate_parameters())

```
FedAvg Padrão:
  - Média ponderada dos parâmetros dos clientes
  - Pesos = amostras_treino_cliente / total_amostras

Variantes específicas de algoritmo:
  - FedProx: Adiciona termo de regularização
  - pFedMe: Operador proximal personalizado
  - FedALA: Agregação local adaptativa
  - MOON: Loss contrastivo em diferenças de modelos
  - etc.
```

### 13.5 Exemplo de Fluxo de Dados (FedAvg com CIFAR-10)

```
main.py
  └─> FedAvg.__init__()
      └─> Server.__init__() + setup clientAVG
  └─> FedAvg.train()
      └─> Loop de rodadas:
          ├─> select_clients() [10/20 clientes]
          ├─> send_models() [copia modelo global para clientes]
          ├─> para cada cliente: clientAVG.train()
          │   ├─> load_train_data()
          │   ├─> se DP: initialize_dp() [wrapping Opacus]
          │   ├─> para época em local_epochs:
          │   │   └─> atualizações SGD com clipping de gradiente
          │   └─> se DP: get_dp_params() [rastreia epsilon]
          ├─> receive_models() [coleta atualizações]
          ├─> aggregate_parameters() [média FedAvg]
          └─> evaluate() [testa em conjunto de teste global]
      └─> save_results() [HDF5]
```

---

## 14. Configuração e Dependências

### 14.1 Configuração de Ambiente (env_cuda_latest.yaml)

```yaml
name: fl
channels:
  - pytorch
  - nvidia
  - defaults
dependencies:
  - python=3.8+
  - torch==2.0.1
  - torchvision
  - torchtext
  - torchaudio
  - opacus              # Privacidade Diferencial
  - scikit-learn
  - pandas
  - scipy
  - numpy
  - h5py
  - matplotlib
  - seaborn
  - cvxpy              # Otimização
  - calmsize           # Monitoramento de memória
  - memory-profiler
  - ujson              # JSON rápido
```

### 14.2 Configuração de Dataset (formato JSON)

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

### 14.3 Argumentos de Linha de Comando (main.py)

**Dataset & Modelo:**
```bash
-data/--dataset       # MNIST, Cifar10, Cifar100, etc.
-m/--model            # cnn, mlr, dnn, resnet, lstm, etc.
-algo/--algorithm     # FedAvg, FedProx, FedALA, etc.
```

**Treinamento:**
```bash
-gr/--global_rounds           # Total de rodadas de comunicação (default: 20)
-ls/--local_epochs            # Épocas locais por cliente (default: 1)
-lr/--local_learning_rate     # Taxa de aprendizado (default: 0.005)
-lbs/--batch_size             # Tamanho do batch local (default: 10)
-nc/--num_clients             # Número de clientes (default: 20)
```

**Privacidade:**
```bash
-dp/--privacy         # True/False (habilitar DP)
-dps/--dp_sigma       # Multiplicador de ruído (default: 0.0)
```

**Cenários Práticos:**
```bash
-cdr/--client_drop_rate    # Taxa de dropout de clientes
-tsr/--train_slow_rate     # Proporção de treinadores lentos
-ssr/--send_slow_rate      # Proporção de enviadores lentos
-ts/--time_select          # Seleção baseada em tempo
```

### 14.4 Requisitos de Setup

1. **CUDA 11.6+** (para aceleração GPU)
2. **Ambiente Conda** de env_cuda_latest.yaml
3. **Datasets pré-gerados** no diretório `dataset/`
4. **Acesso de escrita** a `results/` para salvar saídas

---

## 15. Exemplos de Uso

### 15.1 Executando FedAvg Básico

```bash
# Passo 1: Gerar dataset
cd ./dataset
python generate_cifar10.py noniid - dir

# Passo 2: Executar FedAvg
cd ../system
python main.py \
  -data Cifar10 \
  -m cnn \
  -algo FedAvg \
  -gr 200 \
  -nc 20 \
  -ls 5 \
  -lr 0.005
```

### 15.2 FedAvg com Privacidade Diferencial

```bash
python main.py \
  -data Cifar10 \
  -m cnn \
  -algo FedAvg \
  -gr 200 \
  -nc 20 \
  -ls 5 \
  -lr 0.005 \
  -dp True \
  -dps 0.5
```

### 15.3 Algoritmo Personalizado (FedProx)

```bash
python main.py \
  -data Mnist \
  -m cnn \
  -algo FedProx \
  -gr 100 \
  -nc 10 \
  -ls 3 \
  -mu 0.01
```

### 15.4 Saídas

- `results/Cifar10_FedAvg_*.h5` - Acurácia, loss, AUC por rodada
- `results/Cifar10_FedAvg_*_epsilon.h5` - Orçamento de privacidade por rodada
- Logs de console - Progresso, métricas de privacidade, tempo

---

## Tabela Resumo

| Aspecto | Detalhes |
|---------|----------|
| **Linguagem** | Python 3.8+ |
| **Framework** | PyTorch 2.0+ |
| **Algoritmos** | 35+ (8 tFL, 27 pFL) |
| **Datasets** | 19 (imagem, texto, IoT) |
| **Modelos** | 15+ arquiteturas |
| **Privacidade** | Opacus (RDP accounting) |
| **Cenários** | Label Skew, Feature Shift, IoT |
| **Distribuições** | IID, Non-IID (pathological, Dirichlet) |
| **Tamanho do Código** | ~18.000 linhas |
| **Suporte GPU** | CUDA 11.6+ |
| **Licença** | GNU GPL v2 |

---

## Referências

- Repositório Original: https://github.com/TsingZ0/PFLlib
- Opacus (DP): https://opacus.ai/
- Artigo FedAvg: McMahan et al., "Communication-Efficient Learning of Deep Networks from Decentralized Data"
- Artigo DP-SGD: Abadi et al., "Deep Learning with Differential Privacy"
