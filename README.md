# Análise de Tomada de Decisão em Partidas de Futebol Eletrônico por meio de Behavioral Cloning

## Descrição

Este repositório contém o código-fonte desenvolvido para o Trabalho de Conclusão de Curso (TCC) em Ciência da Computação da PUC Minas.

O objetivo do trabalho é investigar a utilização de técnicas de **Behavioral Cloning** para prever ações realizadas por jogadores humanos em partidas de futebol eletrônico utilizando o ambiente **Google Research Football (GRF)**.

A partir de demonstrações humanas coletadas durante partidas, foi construído um conjunto de dados contendo informações sobre o estado do jogo e a ação executada pelo jogador. Esses dados foram utilizados para treinar um modelo de aprendizado supervisionado capaz de prever a próxima ação do jogador com base no estado atual da partida.

Além da predição de ações, o projeto propõe uma ferramenta de apoio à análise de tomada de decisão, identificando divergências entre a ação realizada pelo jogador e a ação prevista pelo modelo.

---

## Objetivos

* Coletar demonstrações humanas no Google Research Football.
* Construir uma base de dados contendo estados do jogo e ações realizadas.
* Identificar automaticamente eventos relevantes, como passes e chutes.
* Treinar um modelo de Behavioral Cloning para prever ações humanas.
* Avaliar a capacidade do modelo de reproduzir padrões de tomada de decisão.
* Identificar divergências entre decisões reais e decisões previstas.

---

## Pipeline

O processo completo é dividido nas seguintes etapas:

### 1. Coleta de Dados

O script `play_game.py` executa partidas no Google Research Football enquanto registra:

* Estados do ambiente;
* Posições dos jogadores;
* Informações da bola;
* Sticky actions;
* Ações realizadas pelo jogador humano.

Os dados são armazenados em arquivos JSONL para processamento posterior.

### 2. Sincronização Temporal

O script `le_json2.py` processa os dados coletados e sincroniza o cronômetro da partida com os frames registrados.

Essa etapa adiciona informações temporais que permitem relacionar eventos do jogo com momentos específicos da partida.

### 3. Identificação de Eventos

Os scripts de detecção analisam a sequência de frames para identificar eventos relevantes:

#### Passes

A detecção de passes considera:

* Posse inicial da bola por um jogador;
* Transferência de posse para outro jogador da mesma equipe;
* Ausência de interceptação adversária;
* Respeito a uma janela temporal definida.

#### Chutes

A detecção de chutes considera:

* Posse da bola pela equipe controlada;
* Região ofensiva do campo;
* Perda de posse da bola;
* Velocidade mínima da bola;
* Direção compatível com um chute ao gol.

Os resultados foram validados manualmente por meio da análise de replays.

### 4. Construção do Dataset

O script `montar_dataset_final.py` consolida os dados processados em um único dataset contendo:

* Informações do estado do jogo;
* Eventos identificados;
* Ação executada pelo jogador;
* Metadados da partida.

### 5. Treinamento do Modelo

Foi utilizada uma rede neural do tipo **Multilayer Perceptron (MLP)** implementada em PyTorch.

O modelo recebe como entrada o estado do jogo e prevê uma das seguintes ações:

* Idle
* Move
* Pass
* Shot
* Sprint

### 6. Avaliação

O desempenho do modelo é avaliado por meio de:

* Accuracy
* Precision
* Recall
* F1-Score
* Matriz de Confusão

Além das métricas quantitativas, são analisados exemplos de previsões corretas e divergências entre ações reais e previstas.

### 7. Análise de Divergências

Após o treinamento, o modelo é utilizado para gerar previsões sobre partidas registradas.

Os casos em que a ação prevista difere da ação executada pelo jogador podem indicar:

* Decisões incomuns;
* Situações ambíguas;
* Possíveis oportunidades de análise tática.

Esses eventos são utilizados para gerar clipes e relatórios que auxiliam na revisão das partidas.

---

## Tecnologias Utilizadas

* Python
* PyTorch
* Scikit-Learn
* NumPy
* Pandas
* Google Research Football

---

## Estrutura do Projeto

```text
Pipeline/
├── play_game.py
├── le_json2.py
├── detecta_passes.py
├── detecta_chutes.py
├── montar_dataset_final.py
├── predicao.py
└── ...
```

---

## Resultados

Os experimentos realizados demonstraram que o modelo foi capaz de aprender padrões relevantes de tomada de decisão humana, alcançando aproximadamente **86% de acurácia** na tarefa de classificação das ações analisadas.

Os resultados indicam que técnicas de Behavioral Cloning podem ser utilizadas não apenas para reproduzir comportamentos observados, mas também para apoiar a análise de decisões em ambientes de futebol eletrônico.

---

## Autor

Gabriel de Oliveira Barbosa

Trabalho de Conclusão de Curso – Ciência da Computação

PUC Minas
