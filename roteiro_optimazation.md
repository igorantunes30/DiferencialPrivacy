# Otimização de Ruído em Aprendado Federado com Privacidade Diferencial

## 1. Objetivo

O objetivo é otimizar a alocação de ruído (σ) por cliente em um sistema de Aprendizado Federado com Privacidade Diferencial (DP), buscando:

- Maximizar a acurácia do modelo global
- Minimizar o orçamento de privacidade (ε)

---

## 2. Motivação

A abordagem padrão utiliza um valor fixo de ruído (σ) para todos os clientes:

σ₁ = σ₂ = ... = σₙ

Essa abordagem ignora heterogeneidade entre clientes, como:

- Tamanho do dataset local
- Qualidade dos dados
- Participação no treinamento

Hipótese:
> Uma alocação não uniforme de σ pode melhorar o trade-off entre acurácia e privacidade.

---

## 3. Formulação do Problema

### Variáveis de decisão

σ = [σ₁, σ₂, ..., σₙ]

Onde:

- σᵢ é o ruído aplicado ao cliente i

---

### Função objetivo

Forma escalar:

max f(σ) = Acc(σ) - λ · ε(σ)

ou alternativa:

max f(σ) = Acc(σ) / ε(σ)

---

### Restrições

- 0 ≤ σᵢ ≤ σ_max (baseline)
- ε(σ) ≤ ε_baseline (opcional)

---

## 4. Baseline

Configuração padrão:

σᵢ = σ_baseline ∀ i

Exemplo:

σᵢ = 2

Esse baseline será usado para comparação.

---

## 5. Estratégia de Otimização

### Método escolhido

Metaheurística (PSO - Particle Swarm Optimization)

Motivos:

- Não requer gradiente
- Funciona com função custo cara
- Converge com poucas avaliações

---

### Vetor reduzido (agrupamento)

Para reduzir custo:

σ = [σ_low, σ_mid, σ_high]

Clientes são agrupados por:

- tamanho de dataset
- ou características similares

---

## 6. Avaliação (Fitness)

Para cada vetor σ:

1. Atribuir σ aos clientes
2. Executar treino federado reduzido
3. Coletar:
   - acurácia (Acc)
   - orçamento de privacidade (ε)
4. Calcular:

f(σ) = Acc - λ·ε

---

## 7. Redução de Custo Computacional

Para viabilizar otimização:

- Reduzir número de rounds (ex: 10)
- Reduzir número de clientes ativos por rodada
- Usar apenas 1 época local
- Desativar DLG durante otimização
- Usar subconjunto de dados (opcional)

---

## 8. Métricas de Avaliação

### Principal

- Curva ε vs Acc

### Complementares

- Acc vs round
- ε vs round

---

## 9. Critério de Sucesso

A abordagem é considerada melhor se:

- Acc_seu > Acc_baseline para mesmo ε  
ou  
- ε_seu < ε_baseline para mesma Acc  

Ideal:

- Curva ε vs Acc dominante sobre baseline

---

## 10. Considerações Importantes

### Divergência de gradiente

σ diferentes entre clientes podem causar:

- instabilidade
- viés na agregação

Mitigações:

- limitar diferença entre σᵢ
- usar agregação ponderada

---

### Trade-off fundamental

- σ ↑ → ε ↓ → Acc ↓  
- σ ↓ → ε ↑ → Acc ↑  

Não existe solução ótima global sem trade-off.

---

## 11. Extensões Futuras

- σ adaptativo por rodada
- otimização multiobjetivo (Pareto)
- uso de DRL para ambiente dinâmico
- inclusão de divergência no custo

---

## 12. Conclusão

A proposta consiste em substituir o ruído uniforme por uma alocação otimizada por cliente, respeitando restrições de privacidade e comparando diretamente com o baseline.

Essa abordagem busca demonstrar que:

> A alocação uniforme de ruído é subótima em cenários federados heterogêneos.
