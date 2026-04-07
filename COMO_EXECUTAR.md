# Como Executar — PFLlib-DP

## Requisitos

- Python 3.11 (ambiente conda `fl` em `/home/gercom/anaconda3/envs/fl`)
- CUDA 12.1 + GPU (recomendado; CPU funciona, mas é muito lento)
- tmux (para processos persistentes via SSH)

### Dependências Python

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install streamlit
```

Versões testadas: `torch 2.1.2+cu121`, `opacus 1.4.1`, `streamlit 1.55.0`

> **Python a usar sempre:** `/home/gercom/anaconda3/envs/fl/bin/python`

---

## Estrutura de diretórios relevante

```
PFLlib-DP/
├── system/
│   ├── run_full_comparison.py  # entry point principal — roda todos os experimentos + AG
│   ├── resume_ag.py            # retoma o AG após crash usando cache
│   ├── optimize_sigma.py       # otimização standalone do AG (uso alternativo)
│   ├── dashboard.py            # dashboard Streamlit
│   ├── flcore/servers/         # servidores FL (SCAFFOLD, FedAvg)
│   ├── flcore/clients/         # clientes com Opacus (DP)
│   ├── optimization/           # AG, fitness, agrupamento de clientes
│   └── utils/data_utils.py     # leitura de dados (com retry automático em falhas de I/O)
├── dataset/
│   └── Cifar10/                # dados particionados por cliente (gerados antes da execução)
└── results/
    └── csv/                    # CSVs de resultado (rounds, indivíduos, gerações, comparação final)
```

---

## 1. Gerar o dataset (só precisa fazer uma vez)

```bash
cd dataset
python generate_Cifar10.py --num_clients 20 --niid --balance False --partition dir --alpha 0.1
```

---

## 2. Iniciar o dashboard (em tmux)

O dashboard deve estar rodando antes da otimização para exibir progresso em tempo real.

```bash
tmux new-session -d -s dashboard
tmux send-keys -t dashboard \
  "cd /home/vilhena/DP_lacis/Code/PFLlib-DP/system && \
   /home/gercom/anaconda3/envs/fl/bin/streamlit run dashboard.py \
   --server.address 0.0.0.0 --server.port 8501" Enter
```

Acesso: `http://<IP_DO_SERVIDOR>:8501`

---

## 3. Iniciar a comparação completa (em tmux)

Roda todos os experimentos em sequência: sigma=0, sigmas fixos (1, 4, 12, 20) e otimização AG.

```bash
tmux new-session -d -s fl_comparison
tmux send-keys -t fl_comparison \
  "cd /home/vilhena/DP_lacis/Code/PFLlib-DP/system && \
   /home/gercom/anaconda3/envs/fl/bin/python -u run_full_comparison.py \
     --rounds 50 --clients 20 --device_id 0 \
     --population 10 --generations 10 \
     2>&1 | tee /tmp/fl_comparison.log" Enter
```

### Parâmetros principais

| Parâmetro | Descrição | Padrão |
|---|---|---|
| `--rounds` | Rounds globais de FL por avaliação | `50` |
| `--clients` | Número de clientes | `20` |
| `--device_id` | GPU ID | `0` |
| `--population` | Tamanho da população do AG | `10` |
| `--generations` | Número de gerações do AG | `10` |
| `--skip_ag` | Pula a otimização AG (usa resultado salvo) | desligado |
| `--skip_fixed` | Pula os runs de sigma fixo | desligado |

### Saídas em `results/csv/`

| Arquivo | Conteúdo |
|---|---|
| `comparison_rounds_<ts>.csv` | Uma linha por round × configuração (curvas completas) |
| `comparison_summary_<ts>.csv` | Uma linha por configuração (métricas finais) |
| `comparison_rounds_latest.csv` | Mesma coisa, sobrescrito a cada run |
| `comparison_summary_latest.csv` | Mesma coisa, sobrescrito a cada run |
| `optimization_generations.csv` | Histórico por geração do AG (fitness, ε, σ) |
| `optimization_individuals.csv` | Histórico por indivíduo avaliado no AG |
| `training_rounds.csv` | Todos os rounds de treino (AG + baselines) |

---

## 4. Trocar dataset ou algoritmo

Os scripts `run_full_comparison.py` e `resume_ag.py` têm dataset e algoritmo **fixados no código**.
Para mudar, edite as linhas indicadas abaixo antes de executar.

---

### 4.1 Trocar dataset

#### Datasets disponíveis (já particionados)

| Nome no código | Pasta em `dataset/` | `in_features` | `dim` (CNN) |
|---|---|---|---|
| `"Cifar10"` | `dataset/Cifar10/` | `3` | `1600` |
| `"mnist"` | `dataset/mnist/` | `1` | `1024` |

> Para gerar outro dataset: `cd dataset && python generate_<nome>.py --num_clients 20 --niid --balance False --partition dir --alpha 0.1`

#### Edições em `system/run_full_comparison.py`

```python
# Linha 68 — nome do dataset
a.dataset = "Cifar10"        # → "mnist"

# Linha 118 — modelo compatível com o dataset
a.model = FedAvgCNN(in_features=3, num_classes=10, dim=1600).to(device)
# → FedAvgCNN(in_features=1, num_classes=10, dim=1024).to(device)   # MNIST
```

> O nome do dataset deve bater exatamente com o nome da pasta em `dataset/` (case-sensitive).

---

### 4.2 Trocar algoritmo

#### Algoritmos suportados com DP

| Algoritmo | Classe servidor | Classe cliente | Observações |
|---|---|---|---|
| **SCAFFOLD** *(padrão)* | `SCAFFOLD` | `clientSCAFFOLD` | Correção de drift de cliente; mais estável com DP |
| **FedAvg** | `FedAvg` | `clientAVG` | Algoritmo base; mais simples |
| **FedALA** | `FedALA` | `clientALA` | Agregação adaptativa local; requer parâmetros extras |

Todos herdam o mecanismo de DP via `clientbase.py` — o `privacy` e `dp_sigma` funcionam da
mesma forma em qualquer um.

---

#### SCAFFOLD → FedAvg

**`system/run_full_comparison.py`** — altere as seguintes linhas:

```python
# Linha 36-37 — imports
from flcore.servers.serverscaffold import SCAFFOLD        # remover
from flcore.clients.clientscaffold import clientSCAFFOLD  # remover

from flcore.servers.serveravg import FedAvg               # adicionar
from flcore.clients.clientavg import clientAVG            # adicionar

# Linha 84 — label no args
a.algorithm = "SCAFFOLD"    # → "FedAvg"

# Linha 151 — instanciação do servidor
server = SCAFFOLD(args, times=0)    # → FedAvg(args, times=0)

# Linhas 253-254 — classes no AG (dentro de run_ag_optimization)
server_class=SCAFFOLD,       # → server_class=FedAvg,
client_class=clientSCAFFOLD, # → client_class=clientAVG,
```

---

#### SCAFFOLD → FedALA

FedALA requer três parâmetros extras no `args`. Além das substituições de import/classes acima:

```python
# Linha 36-37 — imports
from flcore.servers.serverala import FedALA
from flcore.clients.clientala import clientALA

# Linha 84
a.algorithm = "FedALA"

# Linha ~100 — adicionar parâmetros específicos do ALA (dentro de make_args)
a.eta         = 1.0    # taxa de aprendizado da agregação local
a.rand_percent = 80    # % de dados locais usados para calibrar a agregação
a.layer_idx   = 0      # índice da camada a partir da qual ALA é aplicado (0 = todas)

# Linha 151
server = FedALA(args, times=0)

# Linhas 253-254
server_class=FedALA,
client_class=clientALA,
```

---

#### Edições equivalentes em `system/resume_ag.py`

As mesmas substituições de import e classes valem para `resume_ag.py` nas linhas:

```python
# Linhas 29-30 — imports
from flcore.servers.serverscaffold import SCAFFOLD        # substituir
from flcore.clients.clientscaffold import clientSCAFFOLD  # substituir

# Linha 100
args.algorithm = "SCAFFOLD"   # → nome do algoritmo

# Linhas 110-111
server_class=SCAFFOLD,        # → nova classe
client_class=clientSCAFFOLD,  # → nova classe
```

---

### 4.3 Combinações testadas

| Dataset | Algoritmo | Status |
|---|---|---|
| Cifar10 | SCAFFOLD | Validado |
| Cifar10 | FedAvg | Funciona (sem ajustes adicionais) |
| mnist | SCAFFOLD | Funciona (só mudar dataset + modelo) |
| Cifar10 | FedALA | Requer os parâmetros ALA acima |

---

## 5. Retomar após crash (resume_ag.py)

Se a execução do AG for interrompida (erro de I/O, queda de sessão SSH, etc.), use `resume_ag.py`.
Ele carrega o cache de `/tmp/fl_curves_history.json` e re-executa o AG deterministicamente —
indivíduos já avaliados são pulados (cache hit instantâneo), e só os novos são treinados.

```bash
tmux new-session -d -s fl_resume   # ou use uma sessão existente
tmux send-keys -t fl_resume \
  "cd /home/vilhena/DP_lacis/Code/PFLlib-DP/system && \
   /home/gercom/anaconda3/envs/fl/bin/python -u resume_ag.py \
     --rounds 50 --clients 20 --device_id 0 \
     --population 10 --generations 10 \
     2>&1 | tee /tmp/fl_resume.log" Enter
```

> **Pré-requisito:** `/tmp/fl_curves_history.json` deve existir com dados da execução anterior
> (ele é atualizado automaticamente a cada round durante a otimização).

### Verificar quantos indivíduos estão em cache antes de retomar

```bash
python3 -c "
import json
d = json.load(open('/tmp/fl_curves_history.json'))
ag = [k for k, v in d.items() if v.get('goal') == 'optimization']
print(f'Entradas AG em cache: {len(ag)} / total histórico: {len(d)}')
"
```

---

## 6. Acompanhar progresso

```bash
tmux attach -t fl_comparison    # entrar na sessão (Ctrl+B D para sair sem matar)
tmux attach -t fl_resume        # idem para o resume

tail -f /tmp/fl_comparison.log  # log sem entrar no tmux
tail -f /tmp/fl_resume.log

tmux list-sessions              # listar sessões ativas
```

### Ver estado do round atual

```bash
python3 -c "
import json
p = json.load(open('/tmp/fl_live_progress.json'))
print(f'Run: {p[\"run_id\"]} | Round: {p[\"round\"]}/{p[\"total_rounds\"]} | Acc: {p[\"rs_test_acc\"][-1]:.4f} | {p[\"timestamp\"][:19]}')
"
```

---

## 7. Arquivos temporários em /tmp

| Arquivo | Conteúdo |
|---|---|
| `/tmp/fl_comparison.log` | Log completo do run_full_comparison |
| `/tmp/fl_resume.log` | Log do resume_ag |
| `/tmp/fl_live_progress.json` | Estado do round atual (atualizado a cada round) |
| `/tmp/fl_curves_history.json` | Cache de todos os indivíduos avaliados (usado pelo resume) |

> **Atenção:** esses arquivos ficam em `/tmp` e são apagados se o servidor reiniciar.
> Os resultados definitivos ficam em `results/csv/`.
> **Não apague `/tmp/fl_curves_history.json`** enquanto o AG ainda não terminou — é o único estado de cache disponível para o resume.

---

## 8. Limpar para nova campanha

Só faça isso ao iniciar uma campanha completamente nova (não para retomar):

```bash
echo '{}' > /tmp/fl_curves_history.json
> /tmp/fl_live_progress.json
> /tmp/fl_comparison.log
```

---

## 9. Problemas conhecidos

### `BadZipFile: Bad CRC-32 for file 'data.npy'`

Erro transitório de I/O ao ler arquivos `.npz` do dataset. O `data_utils.py` já tem retry
automático (até 5 tentativas com backoff), então em condições normais o processo se recupera
sozinho. Se persistir, verifique o estado do disco ou pressão de memória no servidor.

### Processo morto no meio do AG

Use o fluxo da **seção 4** (`resume_ag.py`). Desde que `/tmp/fl_curves_history.json` exista,
nenhuma avaliação já feita é repetida.
