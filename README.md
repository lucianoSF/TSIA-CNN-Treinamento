# CNN no CIFAR-10

Treina uma CNN simples no CIFAR-10 (10 classes de imagens coloridas 32×32) e mede o efeito de cada escolha de treinamento. Uma configuração **BASE** é treinada primeiro, e cada experimento muda **uma única coisa** em relação a ela. Cada configuração roda com 3 sementes, e os resultados são a média entre elas. A comparação usa a **validação**, e o **teste** é só reportado.

![Arquitetura da CNN](img/cnn-tsia.png)

## Conceitos

- **Inicialização:** define os pesos iniciais. Com zeros, os neurônios ficam iguais (problema de simetria). Xavier e Kaiming escolhem a escala dos pesos para manter o sinal estável entre as camadas; a Kaiming foi pensada para ReLU.
- **Learning rate:** é o tamanho do passo na direção contrária ao gradiente. Se for alto demais, o treino oscila ou diverge. Se for baixo demais, fica lento.
- **Momentum:** acumula uma "velocidade" com a média dos gradientes anteriores, o que acelera o treino e suaviza o caminho. No PyTorch, é um parâmetro do próprio SGD.
- **Escalonamento do learning rate:** usa um lr alto no começo, para avançar rápido, e baixo no fim, para fazer o ajuste fino. O StepLR reduz em degraus, e o Cosine reduz suavemente.
- **Otimizadores:** o SGD usa o mesmo passo para todos os pesos. O RMSProp adapta o passo de cada peso pelo histórico dos gradientes, e o Adam combina essa adaptação com momentum.
- **Regularização:** reduz o overfitting, ou seja, decorar o treino sem generalizar. A L2 penaliza pesos grandes, e o Dropout desliga neurônios aleatórios durante o treino. O sinal de overfitting é a diferença entre a acurácia de treino e a de validação.
- **Sementes:** fixam os sorteios do treino (pesos iniciais, ordem das imagens e Dropout). Repetir com várias sementes mostra quanto do resultado é sorte.

## Variações testadas

**BASE:** Kaiming · SGD · lr 0.01 · momentum 0.9 · sem scheduler · sem L2 · sem Dropout · 10 épocas

| Item | Na BASE | Variações |
|---|---|---|
| Inicialização | Kaiming | Zeros, Xavier |
| Learning rate | 0.01 | 0.1, 0.05, 0.001 |
| Momentum | 0.9 | 0 |
| Escalonamento do lr | nenhum | StepLR (lr ÷ 10 na metade do treino), Cosine |
| Otimizador | SGD | RMSProp (lr 0.001), Adam (lr 0.001) |
| Regularização | nenhuma | L2 (weight decay 0.005), Dropout 0.5 |
| Combinações | — | (BASE + StepLR), (BASE + StepLR + Dropout), (BASE + StepLR + Dropout + Xavier) (cada passo acumula o anterior) |

## Como executar (testado em Ubuntu 24.04.3 LTS)

**1. Criar o ambiente e instalar as dependências**
```bash
python3 -m venv venv_cnn
source venv_cnn/bin/activate
pip3 install -r requirements.txt
```

**2. Jupyter Lab (`notebook.ipynb`)**
```bash
jupyter lab --no-browser --port 8888
```
Abra o endereço com o token que aparece no terminal e execute as células em ordem.

## Saídas
- `resultados.csv`: uma linha por época, para cada opção e semente, com a configuração e as acurácias de treino, validação e teste.
- `acuracia.png`: a acurácia de validação por época em cada grupo, com a BASE tracejada, e um gráfico de barras com os vencedores de cada grupo.


## Resultados

Os valores são a média de 3 sementes, na última época (10).

| Grupo | Vencedor | Validação | Teste |
|---|---|---|---|
| — | BASE | 70,7% | 70,3% |
| Inicialização | Xavier | 72,4% | 71,3% |
| Learning rate | 0.01 (BASE) | 70,7% | 70,3% |
| Momentum | 0.9 (BASE) | 70,7% | 70,3% |
| Scheduler | StepLR | 73,0% | 72,1% |
| Otimizador | SGD (BASE) | 70,7% | 70,3% |
| Regularização | Dropout 0.5 | 72,9% | 71,8% |
| Combinações | BASE + StepLR + Dropout + Xavier | **73,0%** | **72,4%** |

![Resultados](img/acuracia.png)