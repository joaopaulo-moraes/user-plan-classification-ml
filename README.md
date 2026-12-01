# Classificação de Planos de Usuários com Machine Learning

Neste projeto, construí e avaliei modelos de classificação supervisionada sobre dados comportamentais de uso de clientes (`users_behavior.csv`, com 3.214 registros e variáveis `calls`, `minutes`, `messages`, `mb_used` e alvo binário `is_ultra`) para recomendar planos com meta mínima de **0,75 (75%)** de acurácia.

## Preparação e Divisão dos Dados

Utilizando **Python**, **Pandas** e **scikit-learn**, verifiquei a estrutura do conjunto de dados e estruturei a validação do modelo:

* **Inspeção inicial:** Confirmei 3.214 linhas sem valores nulos, com features numéricas e alvo `is_ultra` em formato inteiro.
* **Divisão treino / validação / teste:** Separei o conjunto de teste (20%) e subdividi o restante para compor os conjuntos de treino e validação (`random_state=54321`).

## Treinamento e Comparação de Modelos

Avaliei a acurácia no conjunto de validação para três famílias de modelos:

* **Árvore de Decisão (`DecisionTreeClassifier`):** Testei `max_depth` de 1 a 20, atingindo cerca de 0,795 de acurácia em `max_depth=2` e caindo conforme a profundidade aumentou (sobreajuste).
* **Regressão Logística (`LogisticRegression`):** Com `solver='liblinear'`, obteve cerca de 0,660 no treino e 0,696 na validação, ficando abaixo da meta de 0,75.
* **Floresta Aleatória (`RandomForestClassifier`):** Variei `n_estimators` de 1 a 20 e obtive o melhor desempenho na validação com `n_estimators=15` (acurácia de cerca de 0,814).

## Avaliação Final no Conjunto de Teste

Treinei o modelo final de **Floresta Aleatória** (`n_estimators=15`, `random_state=54321`) e avaliei no conjunto de teste reservado, alcançando acurácia de aproximadamente **0,759 (75,9%)**, superando o limite mínimo de 0,75.

## Ferramentas e Bibliotecas

* **Python**, **Pandas** e **scikit-learn** (`train_test_split`, `DecisionTreeClassifier`, `LogisticRegression`, `RandomForestClassifier`, `accuracy_score`).
