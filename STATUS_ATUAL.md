# Status Atual — PFLlib-DP

---

## Entrada — 28 de março de 2026, 09:45

### Novos scripts adicionados

| Script | Papel |
|---|---|
| `system/eval_scaffold_best_sigma.py` | Avaliação final do melhor σ do AG (SCAFFOLD): roda treino completo 50 rounds e gera curva acc/round |
| `system/run_fixed_sigma_scaffold.py` | Treino SCAFFOLD com σ fixo para σ ∈ [1, 4, 12, 20] — baseline de comparação |
| `system/plot_scaffold_comparison.py` | Gráfico comparativo: σ fixo vs σ adaptativo (acc, loss, ε por round) |
| `system/plot_acc_epsilon_tradeoff.py` | Gráfico de trade-off Acurácia × ε por round + eficiência Acc/ε |

### Resultados SCAFFOLD arquivados

Resultados da otimização SCAFFOLD movidos para pasta dedicada:

```
results/result_scafford/
├── Cifar10_SCAFFOLD_optimization_20260328_030915.json       ← JSON do AG
├── Cifar10_SCAFFOLD_optimization_20260328_030915_convergence.png
├── SCAFFOLD_best_sigma_curves.json                          ← curvas acc/round do best_sigma
├── SCAFFOLD_best_sigma_acc_per_round.png
└── fixed_sigma/
    ├── SCAFFOLD_sigma1_curves.json
    ├── SCAFFOLD_sigma4_curves.json
    ├── SCAFFOLD_sigma12_curves.json
    ├── SCAFFOLD_sigma20_curves.json
    ├── SCAFFOLD_fixed_sigma_comparison.png
    ├── SCAFFOLD_fixo_vs_adaptativo.png                      ← fixo vs AG side-by-side
    └── SCAFFOLD_acc_epsilon_tradeoff.png                    ← curva de Pareto Acc × ε
```

### Resultados SCAFFOLD — Resumo comparativo

| Configuração | Acc máx | ε final | Acc/ε final |
|---|---|---|---|
| σ fixo = 1 | 23.76% | 6.4604 | 3.68 |
| σ fixo = 4 | 23.17% | 0.9739 | 23.79 |
| σ fixo = 12 | 21.73% | 0.2902 | 73.45 |
| σ fixo = 20 | 19.45% | 0.1767 | 110.07 |
| **σ adaptativo AG** | **20.79%** | **0.2387** | **87.07** |

> O σ adaptativo supera o σ=12 fixo em eficiência de privacidade (Acc/ε) mantendo acurácia equivalente.

### Alteração em `optimize_sigma.py`

O algoritmo de otimização foi trocado de **SCAFFOLD → FedAvg** para nova campanha:

| Item alterado | Antes | Depois |
|---|---|---|
| Import servidor | `serverscaffold.SCAFFOLD` | `serveravg.FedAvg` |
| Import cliente | `clientscaffold.clientSCAFFOLD` | `clientavg.clientAVG` |
| Classes no evaluator | `SCAFFOLD / clientSCAFFOLD` | `FedAvg / clientAVG` |
| Default `--algorithm` | `"SCAFFOLD"` | `"FedAvg"` |

### Otimização FedAvg em execução (tmux: `fl_opt`)

```bash
python optimize_sigma.py -data Cifar10 -m cnn -nc 20 -gr 20 --population 10 --ga_generations 10
```

Log: `tail -f /tmp/fl_opt_run.log`
Resultado será salvo em: `results/optimization/Cifar10_FedAvg_optimization_<timestamp>.json`

---

## Entrada — 25 de março de 2026, 17:16

### Sistema iniciado via tmux

Dois processos iniciados em background (sobrevivem ao fechamento do SSH):

| Sessão tmux | O que faz | Acesso |
|---|---|---|
| `dashboard` | Streamlit dashboard | http://192.168.1.9:8501 |
| `fl_opt` | Otimização AG — CIFAR-10 | `tmux attach -t fl_opt` |

Comando da otimização:
```bash
python optimize_sigma.py -data Cifar10 -m cnn -nc 20 -gr 20 --population 10 --ga_generations 10
```

> **Correção aplicada:** argumento correto é `--ga_generations` (não `--generations` como usado antes).

Logs zerados antes do início para não misturar com execuções anteriores:
- `/tmp/fl_opt_run.log`
- `results/optimization_run.log`

Para reconectar após fechar SSH:
```bash
tmux attach -t fl_opt      # acompanhar otimização
tmux attach -t dashboard   # acompanhar dashboard
```

---

## Entrada — 25 de março de 2026, 03:25

---

## O que é este projeto

**PFLlib-DP** é uma plataforma de pesquisa em **Aprendizado Federado (FL)** com **Privacidade Diferencial (DP)**. A ideia central é treinar modelos de forma distribuída entre vários clientes (sem centralizar dados) e, ao mesmo tempo, proteger a privacidade de cada cliente adicionando ruído gaussiano aos gradientes via biblioteca **Opacus**.

O diferencial do projeto em relação ao PFLlib original é a camada de otimização: um **Algoritmo Genético (AG)** que descobre automaticamente qual nível de ruído (σ — sigma) cada cliente deve usar, buscando o melhor equilíbrio entre acurácia do modelo e privacidade gasta (ε — epsilon).

---

## O que está rodando agora

### Experimento em execução: Otimização de Sigma — CIFAR-10

O script `system/optimize_sigma.py` foi executado hoje com o seguinte setup:

| Parâmetro | Valor |
|---|---|
| Dataset | CIFAR-10 (20 clientes, non-IID, α=0.1) |
| Modelo | FedAvgCNN |
| Clientes | 20 |
| Rodadas globais | 20 |
| Épocas locais | 1 |
| População AG | 10 indivíduos |
| Gerações AG | 10 |
| Sigma range | [1.0, 20.0] |
| Função fitness | Linear: `f = Acc − 0.1·ε` |
| GPUs | 2× (multi-GPU paralelo) |

### Resultado da última execução

O processo **terminou com sucesso de treinamento**, mas falhou na serialização JSON ao salvar resultados (bug corrigido — ver seção de correções).

**Métricas finais:**

| Métrica | Valor |
|---|---|
| Melhor acurácia | 18.07% |
| Epsilon médio (round 20) | 0.3950 |
| Melhor fitness | ~0.1750 |
| Tempo médio por round | 9.87s |

---

## Pipeline completo do sistema

### Fase 1 — Setup

```
1. Carrega CIFAR-10 particionado por Dirichlet (α=0.1)
2. Analisa tamanho dos datasets por cliente
3. Cria ClientGrouper → agrupa clientes em 3 faixas (low / mid / high)
4. Inicializa FitnessEvaluator com cache de avaliações
```

### Fase 2 — Algoritmo Genético

Cada **indivíduo** do AG representa um vetor σ = [σ_low, σ_mid, σ_high] (um sigma por grupo de clientes). A avaliação de cada indivíduo dispara um treinamento FL completo:

```
Para cada geração (1 a 10):
  ├─ Avaliar cada indivíduo:
  │   ├─ Mapear σ_vetor → sigma por cliente (via ClientGrouper)
  │   ├─ Criar servidor FedAvg com esses sigmas
  │   └─ Rodar 20 rounds de FL com DP:
  │       ├─ Cada cliente treina 1 época local
  │       ├─ Opacus recorta gradientes (max_norm=1.0)
  │       ├─ Adiciona ruído: N(0, σ·||grad||)
  │       └─ Acumula ε via contabilidade RDP (delta=1e-5)
  │
  ├─ Fitness: f = Acurácia − 0.1 × Epsilon
  ├─ Seleção por torneio (k=3)
  ├─ Crossover uniforme (taxa=80%)
  ├─ Mutação gaussiana (taxa=20%, clip em [1.0, 20.0])
  └─ Elitismo: top-2 preservados
```

### Fase 3 — Resultados

```
├─ Melhor configuração σ* salva em JSON
├─ Plot de convergência (4 subplots: fitness, acurácia, epsilon)
└─ Comparação com baseline (todos σ = σ_max)
```

---

## Agrupamento de clientes (ClientGrouper)

O AG opera em apenas 3 dimensões (em vez de 20) graças ao agrupamento por tamanho de dataset:

| Grupo | Clientes | Samples aprox. |
|---|---|---|
| low | 7 clientes | 873 – 1.560 |
| mid | 6 clientes | 1.215 – 2.230 |
| high | 7 clientes | 2.325 – 4.495 |

Isso reduz o espaço de busca de 20 dimensões para 3, acelerando a convergência do AG.

---

## Privacidade Diferencial — Como funciona

Cada cliente usa a **PrivacyEngine do Opacus** com contabilidade RDP:

```python
# Por cliente, por round:
privacy_engine = PrivacyEngine(accountant="rdp")
model, optimizer, loader = privacy_engine.make_private(
    module=model,
    optimizer=optimizer,
    data_loader=loader,
    noise_multiplier=dp_sigma,   # sigma otimizado pelo AG
    max_grad_norm=1.0
)

# Após o treino local:
epsilon = privacy_engine.get_epsilon(delta=1e-5)
# epsilon cresce a cada round — budget acumulado
```

**Relação sigma ↔ privacidade:**
- σ alto → muito ruído → ε pequeno (privacidade forte, acurácia baixa)
- σ baixo → pouco ruído → ε grande (privacidade fraca, acurácia melhor)

---

## Correção aplicada hoje

### Bug: `FedAvgCNN is not JSON serializable`

**Causa:** O dict de resultados continha objetos numpy (`ndarray`, `float64`) e a referência ao modelo PyTorch (`args.model`), que o `json.dump` padrão não consegue serializar.

**Correção em `optimize_sigma.py`:**

Adicionada classe `_NumpyEncoder` antes de `save_results()`:

```python
class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return str(obj)  # fallback: converte FedAvgCNN → "FedAvgCNN"
```

E o `json.dump` atualizado:
```python
json.dump(result, f, indent=2, cls=_NumpyEncoder)
```

---

## Observações sobre os resultados

- **Acurácia baixa (18%)** é esperada: apenas 20 rounds com 1 época local e DP forte são insuficientes para convergência no CIFAR-10.
- **Convergência rápida do AG** (2 gerações): o espaço de busca com 3 dimensões e a função fitness suave favorecem convergência precoce.
- **Sigma → σ_max para quase todos os clientes**: o AG descobriu que aumentar o ruído (privacidade mais forte) pouco prejudica a acurácia nesse regime de poucos rounds — o gargalo é o número de rounds, não o noise.

---

## Arquivos principais

| Arquivo | Papel |
|---|---|
| `system/optimize_sigma.py` | Entry point da otimização |
| `system/optimization/genetic_algorithm.py` | AG: Individual + GeneticAlgorithm |
| `system/optimization/fitness.py` | Avaliação de fitness (roda FL) |
| `system/optimization/client_groups.py` | Agrupamento de clientes |
| `system/flcore/servers/serveravg.py` | Servidor FedAvg com DP |
| `system/flcore/clients/clientavg.py` | Cliente com Opacus |
| `system/utils/privacy.py` | Integração PrivacyEngine |
| `results/optimization/` | JSONs e plots dos experimentos |
| `/tmp/fl_opt_run.log` | Log da execução atual (tmux: `fl_opt`) |
