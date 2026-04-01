# Guia de Visualização em Tempo Real com TensorBoard

Este guia explica como usar o TensorBoard para visualizar o treinamento do PFLlib-DP em tempo real.

## Instalação

O TensorBoard já está incluído no arquivo `env_cuda_latest.yaml`. Se precisar instalar manualmente:

```bash
pip install tensorboard
```

## Como Usar

### 1. Executar Experimento com TensorBoard

Adicione a flag `-tb True` ao comando de treinamento:

```bash
cd system

# Exemplo básico com TensorBoard
python main.py -data Cifar10 -algo FedAvg -m cnn -gr 100 -nc 20 -tb True

# Exemplo com privacidade diferencial
python main.py -data mnist -algo FedAvg -m cnn -gr 50 -nc 50 -dp True -dps 0.5 -tb True

# Exemplo completo
python main.py -data Cifar10 -algo FedProx -m resnet -gr 200 -nc 100 \
    -lr 0.01 -lbs 32 -jr 0.3 -mu 0.01 -tb True
```

### 2. Iniciar o TensorBoard

**Opção A - Usando o script auxiliar:**
```bash
cd system
python start_tensorboard.py
```

**Opção B - Comando direto:**
```bash
cd system
tensorboard --logdir=./runs
```

### 3. Acessar a Interface

Abra o navegador e acesse:
```
http://localhost:6006
```

## Métricas Visualizadas

### Training (Treinamento)
| Métrica | Descrição |
|---------|-----------|
| Training/Loss | Perda média de treinamento por rodada |
| Training/Learning_Rate | Taxa de aprendizado atual |

### Evaluation (Avaliação)
| Métrica | Descrição |
|---------|-----------|
| Evaluation/Test_Accuracy | Acurácia média no conjunto de teste |
| Evaluation/Test_AUC | AUC médio no conjunto de teste |
| Evaluation/Std_Accuracy | Desvio padrão da acurácia entre clientes |
| Evaluation/Std_AUC | Desvio padrão do AUC entre clientes |

### Privacy (Privacidade)
| Métrica | Descrição |
|---------|-----------|
| Privacy/Epsilon | Budget de privacidade (ε) consumido |
| Privacy/PSNR_dB | PSNR do ataque DLG (quanto maior, menos privado) |

### Performance (Desempenho)
| Métrica | Descrição |
|---------|-----------|
| Performance/Time_per_Round | Tempo de execução por rodada (segundos) |
| Performance/GPU_Memory_MB | Uso de memória GPU (MB) |

### Clients (Clientes)
| Métrica | Descrição |
|---------|-----------|
| Clients/Selected | Número de clientes selecionados |
| Clients/Active | Número de clientes ativos (que completaram) |
| Clients/Accuracy_Distribution | Histograma de acurácias dos clientes |

### Convergence (Convergência)
| Métrica | Descrição |
|---------|-----------|
| Convergence/Best_Accuracy | Melhor acurácia obtida |
| Convergence/Rounds_Since_Best | Rodadas desde a melhor acurácia |

## Interface do TensorBoard

### Abas Principais

1. **Scalars**: Gráficos de métricas ao longo das rodadas
2. **Histograms**: Distribuições de pesos e gradientes
3. **Text**: Hiperparâmetros do experimento

### Funcionalidades Úteis

- **Smoothing**: Ajuste o slider para suavizar as curvas
- **Comparação**: Selecione múltiplos experimentos para comparar
- **Download**: Exporte gráficos como PNG ou SVG
- **Auto-refresh**: Os dados atualizam automaticamente a cada 5 segundos

## Comparando Experimentos

O TensorBoard permite comparar múltiplos experimentos lado a lado:

```bash
# Execute múltiplos experimentos
python main.py -data Cifar10 -algo FedAvg -m cnn -gr 100 -tb True
python main.py -data Cifar10 -algo FedProx -m cnn -gr 100 -mu 0.01 -tb True
python main.py -data Cifar10 -algo SCAFFOLD -m cnn -gr 100 -tb True

# Todos aparecerão no TensorBoard para comparação
tensorboard --logdir=./runs
```

## Estrutura de Logs

Os logs são salvos em:
```
system/
└── runs/
    ├── Cifar10_FedAvg_cnn_nc20_gr100_20240323_143052/
    ├── Cifar10_FedProx_cnn_nc20_gr100_20240323_144532/
    └── ...
```

Cada diretório contém:
- `events.out.tfevents.*`: Dados de métricas
- Metadados do experimento

## Limpeza de Logs

Para limpar logs antigos:

```bash
# Remover todos os logs
rm -rf system/runs/*

# Ou remover logs específicos
rm -rf system/runs/Cifar10_FedAvg_*
```

## Dicas

1. **Visualização em tempo real**: Mantenha o TensorBoard aberto enquanto o experimento roda
2. **Múltiplas janelas**: Use abas diferentes do navegador para diferentes visualizações
3. **Porta personalizada**: Use `--port` se a porta 6006 estiver ocupada
4. **Acesso remoto**: Use `--host 0.0.0.0` para acesso de outras máquinas

## Solução de Problemas

### TensorBoard não encontra logs
```bash
# Verifique se os logs existem
ls -la system/runs/

# Execute com caminho absoluto
tensorboard --logdir=/caminho/completo/para/runs
```

### Porta em uso
```bash
# Use outra porta
tensorboard --logdir=./runs --port=6007
```

### Memória insuficiente
```bash
# Limite o número de eventos carregados
tensorboard --logdir=./runs --samples_per_plugin=images=10,scalars=100
```

## Exemplo Completo

```bash
# Terminal 1 - Iniciar TensorBoard
cd /mnt/e/DP_lacis/Code/PFLlib-DP/system
python start_tensorboard.py

# Terminal 2 - Executar experimento
cd /mnt/e/DP_lacis/Code/PFLlib-DP/system
python main.py -data Cifar10 -algo FedAvg -m cnn -gr 100 -nc 20 -nb 10 \
    -lr 0.01 -lbs 32 -tb True

# Abra http://localhost:6006 no navegador para visualizar
```

## Parâmetros do Script start_tensorboard.py

| Parâmetro | Padrão | Descrição |
|-----------|--------|-----------|
| --port | 6006 | Porta do servidor |
| --logdir | ./runs | Diretório de logs |
| --host | localhost | Endereço do host |
| --no-browser | False | Não abrir navegador automaticamente |

---

*Para mais informações sobre TensorBoard, consulte a [documentação oficial](https://www.tensorflow.org/tensorboard).*
