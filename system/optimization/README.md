# Otimização de Sigma para Aprendizado Federado com DP

Este módulo implementa a otimização de alocação de ruído (σ) por cliente usando Algoritmo Genético, conforme especificado em `roteiro_optimazation.md` e `arq_AG.md`.

## Arquitetura

```
optimization/
├── __init__.py
├── genetic_algorithm.py  # Algoritmo Genético
├── fitness.py            # Avaliador de fitness
├── client_groups.py      # Agrupamento de clientes
└── README.md
```

## Uso Básico

```bash
cd system
python optimize_sigma.py -data mnist -m cnn -nc 20 -gr 20
```

## Parâmetros Principais

### Dataset e Modelo
- `-data`: Dataset (mnist, Cifar10, etc.)
- `-m`: Modelo (cnn, dnn, mlr)
- `-nc`: Número de clientes

### Treino FL
- `-gr`: Global rounds (default: 20)
- `-ls`: Local epochs (default: 1)
- `-lr`: Learning rate (default: 0.005)

### Algoritmo Genético
- `--population`: Tamanho da população (default: 10)
- `--ga_generations`: Número de gerações (default: 10)
- `--sigma_min`: Sigma mínimo (default: 0.1)
- `--sigma_max`: Sigma máximo/baseline (default: 2.0)
- `--mutation_rate`: Taxa de mutação (default: 0.2)
- `--crossover_rate`: Taxa de crossover (default: 0.8)
- `--elitism`: Número de elites (default: 2)

### Fitness
- `--fitness_type`: 'linear' ou 'ratio'
  - linear: f(σ) = Acc - λ·ε
  - ratio: f(σ) = Acc / (ε + 1e-6)
- `--lambda_weight`: Peso de ε na fitness linear (default: 0.1)

### Hardware
- `-dev`: Device (cuda ou cpu)
- `-did`: IDs das GPUs (ex: 0 1 para 2 GPUs)

## Exemplos

### MNIST com 2 GPUs
```bash
python optimize_sigma.py \
    -data mnist \
    -m cnn \
    -nc 20 \
    -gr 20 \
    --population 10 \
    --ga_generations 10 \
    -did 0 1
```

### CIFAR-10 com fitness ratio
```bash
python optimize_sigma.py \
    -data Cifar10 \
    -m cnn \
    -nc 20 \
    -gr 20 \
    --fitness_type ratio \
    -did 0 1
```

### Configuração conservadora (mais explorações)
```bash
python optimize_sigma.py \
    -data mnist \
    -m cnn \
    --population 15 \
    --ga_generations 15 \
    --mutation_rate 0.3 \
    --sigma_min 0.05 \
    --sigma_max 3.0
```

## Saída

Os resultados são salvos em `results/optimization/`:

1. **JSON** com configuração otimizada:
   - `best_sigma`: [σ_low, σ_mid, σ_high]
   - `best_accuracy`: Melhor acurácia alcançada
   - `best_epsilon`: Epsilon correspondente
   - `client_groups`: Mapeamento cliente → grupo
   - `convergence`: Dados de convergência

2. **PNG** com gráficos de convergência:
   - Fitness por geração
   - Acurácia por geração
   - Epsilon por geração
   - Valores de σ por geração

## Agrupamento de Clientes

Os clientes são divididos em 3 grupos baseado no tamanho do dataset:

| Grupo | Descrição | Percentil |
|-------|-----------|-----------|
| low | Datasets pequenos | 0-33% |
| mid | Datasets médios | 33-66% |
| high | Datasets grandes | 66-100% |

## Função de Fitness

### Linear (default)
```
f(σ) = Acc - λ·ε
```
- Balanceia acurácia e privacidade
- λ controla o trade-off

### Ratio
```
f(σ) = Acc / (ε + 1e-6)
```
- Maximiza acurácia por unidade de epsilon
- Mais sensível a valores baixos de ε

## Tempo de Execução Estimado

| Config | Avaliações | Tempo (2x 4090) |
|--------|------------|-----------------|
| pop=10, gen=10, gr=20 | ~100 | 1-2 horas |
| pop=5, gen=5, gr=10 | ~25 | 15-30 min |
