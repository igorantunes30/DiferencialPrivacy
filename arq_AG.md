# Arquitetura de Otimização com Algoritmo Genético (GA)

## Alocação de Ruído (σ) por Cliente em Federated Learning com DP

---

## 1. Representação do Indivíduo (Cromossomo)

Cada indivíduo representa uma solução candidata:

σ = [σ₁, σ₂, ..., σₙ]

### Versão recomendada (baixa dimensão)

σ = [σ_low, σ_mid, σ_high]

Mapeamento:

- Grupo 1 → clientes pequenos
- Grupo 2 → médios
- Grupo 3 → grandes

---

## 2. Inicialização da População

Gerar população inicial aleatória:

Para cada indivíduo:

σᵢ ~ Uniform(σ_min, σ_max)

Ex:

σ_min = 0.1  
σ_max = 2.0 (baseline)

População típica:

- 5 a 10 indivíduos (manter pequeno por custo)

---

## 3. Função de Fitness

Para cada indivíduo:

1. Atribuir σ aos clientes
2. Rodar treino federado (reduzido)
3. Coletar:
   - Acc
   - ε
4. Calcular:

fitness = Acc - λ · ε

ou:

fitness = Acc / (ε + 1e-6)

---

## 4. Seleção

Método recomendado:

### Torneio (Tournament Selection)

- selecionar k indivíduos aleatórios
- escolher o melhor entre eles

Motivo:

- simples
- robusto
- bom para fitness ruidoso

---

## 5. Crossover

### Uniform Crossover

Para dois pais:

pai1 = [σ₁, σ₂, σ₃]  
pai2 = [σ₁', σ₂', σ₃']

Filho:

filho[i] = pai1[i] ou pai2[i] (50%)

---

## 6. Mutação

Adicionar ruído pequeno:

σᵢ ← σᵢ + N(0, δ)

Ex:

δ = 0.1

Após mutação:

σᵢ = clip(σᵢ, σ_min, σ_max)

---

## 7. Elitismo

Manter os melhores indivíduos:

- top 1 ou 2 passam direto para próxima geração

Evita perder boas soluções

---

## 8. Loop do Algoritmo

Para cada geração:

1. Avaliar população (fitness)
2. Selecionar pais
3. Aplicar crossover
4. Aplicar mutação
5. Aplicar elitismo
6. Atualizar população

---

## 9. Parâmetros Recomendados

- população: 5–10
- gerações: 5–10
- mutação: 0.1
- crossover: 0.8
- elitismo: 1

---

## 10. Otimizações Críticas

### 1. Treino reduzido

- usar 5–10 rounds
- não usar treino completo

---

### 2. Cache de fitness

evitar reavaliar:

cache[σ] → fitness

---

### 3. Paralelização

avaliar indivíduos em paralelo

---

## 11. Integração com o Sistema

### Função principal

def evaluate(individual):
    set_sigma(individual)
    acc, epsilon = train_fl()
    return acc - λ * epsilon

---

## 12. Critério de Parada

- número fixo de gerações  
ou  
- melhoria mínima

---

## 13. Saída

Melhor indivíduo:

σ* = melhor solução encontrada

---

## 14. Avaliação Final

Rodar:

- treino completo com σ*
- comparar com baseline

---

## 15. Resultado Esperado

- melhor trade-off Acc vs ε
- curva dominante em relação ao baseline

---

## 16. Riscos

- overfitting no treino reduzido
- divergência de gradientes
- custo computacional alto

---

## 17. Extensões

- σ adaptativo por rodada
- multiobjetivo (NSGA-II)
- incluir divergência no fitness
