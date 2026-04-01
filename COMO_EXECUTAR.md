# Como Executar — PFLlib-DP

## Requisitos

- Python 3.10+
- CUDA 12.1 + 2 GPUs (recomendado; CPU funciona, mas é muito lento)
- tmux (para processos persistentes via SSH)

### Dependências Python

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install streamlit
```

Versões testadas: `torch 2.1.2+cu121`, `opacus 1.4.1`, `streamlit 1.55.0`

---

## Estrutura de diretórios relevante

```
PFLlib-DP/
├── system/
│   ├── optimize_sigma.py       # entry point da otimização
│   ├── dashboard.py            # dashboard Streamlit
│   ├── flcore/servers/         # servidores FL (FedAvg com DP)
│   ├── flcore/clients/         # clientes com Opacus
│   └── optimization/           # AG, fitness, agrupamento
├── dataset/
│   └── Cifar10/                # dados particionados (gerados antes da execução)
└── results/
    └── optimization/           # JSONs e plots dos experimentos
```

---

## 1. Gerar o dataset (só precisa fazer uma vez)

```bash
cd dataset
python generate_Cifar10.py --num_clients 20 --niid --balance False --partition dir --alpha 0.1
```

---

## 2. Limpar dados temporários (início de nova campanha)

Sempre limpe antes de iniciar uma nova otimização para não contaminar o dashboard com dados antigos:

```bash
> /tmp/fl_opt_run.log
echo '{}' > /tmp/fl_curves_history.json
> /tmp/fl_live_progress.json
> /tmp/fl_campaign_start.json
```

---

## 3. Iniciar a otimização (em tmux)

```bash
tmux new-session -d -s fl_opt
tmux send-keys -t fl_opt \
  "cd /home/vilhena/DP_lacis/Code/PFLlib-DP/system && \
   python optimize_sigma.py \
     -data Cifar10 \
     -m cnn \
     -nc 20 \
     -gr 20 \
     --population 10 \
     --ga_generations 10 \
     > /tmp/fl_opt_run.log 2>&1" Enter
```

### Parâmetros principais

| Parâmetro | Descrição | Padrão |
|---|---|---|
| `-data` | Dataset (`Cifar10`, `Mnist`, etc.) | `Cifar10` |
| `-m` | Modelo (`cnn`, `dnn`, `mlr`) | `cnn` |
| `-nc` | Número de clientes | `20` |
| `-gr` | Rounds globais de FL por avaliação | `20` |
| `-ls` | Épocas locais por cliente | `1` |
| `--population` | Tamanho da população do AG | `10` |
| `--ga_generations` | Número de gerações do AG | `10` |
| `--sigma_min` | Sigma mínimo (range de busca) | `1.0` |
| `--sigma_max` | Sigma máximo (range de busca) | `20.0` |
| `--lambda_weight` | Peso do epsilon na função fitness (`f = acc − λ·ε`) | `0.1` |
| `--fitness_type` | Tipo de fitness (`linear`) | `linear` |
| `-did` | IDs das GPUs a usar | `0 1` |
| `-v` | Verbose (imprime mais detalhes) | desligado |

---

## 4. Iniciar o dashboard (em tmux)

```bash
tmux new-session -d -s dashboard
tmux send-keys -t dashboard \
  "cd /home/vilhena/DP_lacis/Code/PFLlib-DP/system && \
   streamlit run dashboard.py --server.address 0.0.0.0 --server.port 8501" Enter
```

Acesso: `http://<IP_DO_SERVIDOR>:8501`

---

## 5. Acompanhar / reconectar após SSH

```bash
tmux attach -t fl_opt       # ver log da otimização em tempo real
tmux attach -t dashboard    # ver o processo do dashboard
```

Dentro do tmux: `Ctrl+B D` para sair sem matar o processo.

Para ver o log sem entrar no tmux:
```bash
tail -f /tmp/fl_opt_run.log
```

---

## 6. Verificar se está rodando

```bash
tmux list-sessions

# Checar arquivos de progresso
python3 -c "
import json
p = json.load(open('/tmp/fl_live_progress.json'))
print(f'Run: {p[\"run_id\"]} | Round: {p[\"round\"]}/{p[\"total_rounds\"]} | {p[\"timestamp\"][:19]}')
"
```

---

## 7. Resultados

Ao final da otimização, os resultados são salvos em:

```
results/optimization/
  <Dataset>_<Algo>_optimization_<timestamp>.json    # configuração ótima + métricas
  <Dataset>_<Algo>_optimization_<timestamp>_convergence.png  # gráfico de convergência
```

O JSON contém:
- `best_sigma` — vetor σ ótimo (um valor por cliente)
- `best_accuracy`, `best_epsilon`, `best_fitness` — métricas do melhor indivíduo
- `convergence` — histórico por geração (fitness, acurácia, epsilon)
- `config` — todos os parâmetros usados

---

## Arquivos temporários em /tmp

| Arquivo | Conteúdo |
|---|---|
| `/tmp/fl_opt_run.log` | Log completo da otimização |
| `/tmp/fl_live_progress.json` | Estado do round atual (atualizado a cada round) |
| `/tmp/fl_curves_history.json` | Histórico de todos os indivíduos avaliados na campanha |
| `/tmp/fl_campaign_start.json` | Timestamp de início da campanha (usado pelo dashboard para filtrar dados antigos) |

> Esses arquivos são voláteis — reinicializar o servidor os apaga. Sempre use o JSON em `results/optimization/` como fonte de verdade dos resultados finais.
