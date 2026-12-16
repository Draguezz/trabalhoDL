# Detecção de Insetos-Praga em Lavouras de Arroz com YOLO

Projeto de detecção de objetos que localiza e classifica **5 espécies de insetos-praga** em imagens, usando o modelo **YOLO26 (nano)** da biblioteca [Ultralytics](https://docs.ultralytics.com/).

O modelo recebe uma foto e devolve, para cada inseto encontrado, uma **caixa delimitadora**, a **espécie** e a **confiança** da previsão.

<img width="788" height="713" alt="image" src="https://github.com/user-attachments/assets/1eb2ab46-35e0-417f-a576-bc09bd8887a9" />


## Classes detectadas

| # | Classe |
|---|---|
| 0 | Brown Plant Hopper |
| 1 | Rice Gall Midge |
| 2 | Rice Leaf Hopper |
| 3 | Rice Leaf Roller |
| 4 | Stem Borer |

> Confira a ordem exata das classes no arquivo `data.yaml` do seu dataset.

## Resultados

Métricas obtidas no **conjunto de teste** (127 imagens, 160 instâncias), com treino de 10 épocas:

| Precisão (P) | Recall (R) | mAP50 | mAP50-95 |
|---|---|---|---|
| 0,935 | 0,903 | 0,941 | 0,735 |

Resultado por classe:

| Classe | P | R | mAP50 |
|---|---|---|---|
| Brown Plant Hopper | 0,858 | 0,882 | 0,906 |
| Rice Gall Midge | 0,853 | 0,870 | 0,872 |
| Rice Leaf Hopper | 0,996 | 1,000 | 1,000 |
| Rice Leaf Roller | 0,967 | 0,850 | 0,932 |
| Stem Borer | 1,000 | 0,915 | 0,993 |

O conjunto de teste é pequeno (de 23 a 41 instâncias por classe), então os valores têm margem de incerteza.

## Como funciona

1. **Transfer learning:** o treino parte de um modelo YOLO26n pré-treinado no dataset COCO (80 classes de objetos do cotidiano, sem insetos).
2. **Fine-tuning:** a camada final é trocada para 5 classes e todos os pesos da rede são ajustados com as imagens de insetos anotadas.
3. **Detecção:** a imagem passa pela rede uma única vez, e o modelo prevê caixas, classes e confiança. O YOLO26 é *NMS-free*: a própria rede entrega as detecções sem etapa extra de remoção de duplicatas.

## Requisitos

- Conta Google (para usar o **Google Colab** e o **Google Drive**)
- GPU no Colab (gratuita): menu **Ambiente de execução → Alterar tipo de ambiente de execução → GPU**
- Python 3.8 ou superior (já incluído no Colab)
- Biblioteca `ultralytics` em versão recente (o arquivo `yolo26n.pt` só existe em versões que suportam o YOLO26)

## Estrutura do dataset

O dataset deve estar no formato YOLO, por exemplo exportado do Roboflow. Cada imagem tem um arquivo `.txt` de mesmo nome com as anotações.

```
Insect_Detection/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Cada linha de um arquivo `.txt` descreve um inseto:

```
<id_da_classe> <x_centro> <y_centro> <largura> <altura>
```

Os valores de posição e tamanho são **normalizados** entre 0 e 1.

### O arquivo `data.yaml`

É ele que diz ao código onde estão as imagens de cada conjunto e quais são as classes:

```yaml
train: train/images
val: valid/images
test: test/images

nc: 5
names: ['Brown Plant Hopper', 'Rice Gall Midge', 'Rice Leaf Hopper', 'Rice Leaf Roller', 'Stem Borer']
```

> **Atenção:** os caminhos são resolvidos a partir da localização do `data.yaml`. Datasets exportados do Roboflow costumam vir com caminhos como `../train/images`, que podem falhar no Colab. Se der erro de "imagens não encontradas", ajuste os caminhos ou adicione a linha `path:` com o caminho completo da pasta do dataset.

## Passo a passo

### 1. Enviar o dataset para o Google Drive

Coloque a pasta `Insect_Detection` em `Meu Drive/Colab Notebooks/`.

### 2. Abrir um notebook no Colab e ativar a GPU

Crie um novo notebook e ative a GPU, como descrito em Requisitos.

### 3. Montar o Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')
```

### 4. Instalar a biblioteca

```python
!pip install -U ultralytics
```

### 5. Rodar o código de treino

```python
from ultralytics import YOLO
from IPython.display import Image, display
import glob

DATA = "/content/drive/MyDrive/Colab Notebooks/Insect_Detection/data.yaml"   # confira o nome da pasta

model = YOLO("yolo26n.pt")

# 1. Treino
results = model.train(data=DATA, epochs=10, imgsz=640, device=0)
RUN_DIR = str(results.save_dir)
display(Image(RUN_DIR + "/results.png"))          # curvas do treino

# 2. Validação (pasta valid)
m_val = model.val(data=DATA, split="val", plots=True)
print(f"\nVALIDAÇÃO -> P: {m_val.box.mp:.3f} | R: {m_val.box.mr:.3f} | "
      f"mAP50: {m_val.box.map50:.3f} | mAP50-95: {m_val.box.map:.3f}")

# 3. Teste (pasta test)
m_test = model.val(data=DATA, split="test", plots=True)
print(f"\nTESTE -> P: {m_test.box.mp:.3f} | R: {m_test.box.mr:.3f} | "
      f"mAP50: {m_test.box.map50:.3f} | mAP50-95: {m_test.box.map:.3f}")

# Exemplos de detecção do teste (o modelo desenha as caixas previstas)
for f in sorted(glob.glob(str(m_test.save_dir) + "/*pred.jpg"))[:2]:
    display(Image(f))

# 4. Detecção nas imagens da pasta test
pred = model.predict(
    "/content/drive/MyDrive/Colab Notebooks/Insect_Detection/test/images",
    save=True,
    conf=0.4,
)
print("Imagens com detecção em:", pred[0].save_dir)

# 5. Exportar para ONNX
model.export(format="onnx")
```

### Métricas por classe (opcional)

Para ver precisão, recall e mAP50 de cada espécie, rode depois do bloco de teste:

```python
for i, nome in enumerate(m_test.names.values()):
    print(f"{nome}: P={m_test.box.p[i]:.3f} | R={m_test.box.r[i]:.3f} | "
          f"mAP50={m_test.box.ap50[i]:.3f}")
```

## O que cada parte do código faz

| Etapa | Linha principal | Função |
|---|---|---|
| Carregar modelo | `YOLO("yolo26n.pt")` | Carrega o YOLO26 nano com pesos pré-treinados |
| Treino | `model.train(...)` | Ajusta os pesos com as imagens de `train` e acompanha o desempenho em `val` a cada época |
| Validação | `model.val(split="val")` | Calcula métricas e gráficos no conjunto de validação |
| Teste | `model.val(split="test")` | Calcula as métricas finais em imagens nunca vistas |
| Predição | `model.predict(...)` | Desenha as caixas detectadas nas imagens e salva o resultado |
| Exportação | `model.export(format="onnx")` | Converte o modelo para ONNX, usável fora do PyTorch |

## Parâmetros que você pode ajustar

| Parâmetro | Valor usado | O que faz |
|---|---|---|
| `epochs` | 10 | Quantas vezes o modelo percorre todas as imagens de treino. Para um resultado melhor, use 50 a 100 |
| `imgsz` | 640 | Tamanho para o qual as imagens são redimensionadas. Valores maiores ajudam com insetos pequenos, mas exigem mais memória |
| `device` | 0 | Usa a primeira GPU. Use `"cpu"` se não houver GPU (será bem mais lento) |
| `conf` | 0.4 | Confiança mínima para mostrar uma detecção. Valores menores encontram mais insetos, com mais falsos alarmes |
| `batch` | 16 (padrão) | Quantidade de imagens por passo de treino. Reduza se faltar memória da GPU |

Exemplo com mais épocas:

```python
results = model.train(data=DATA, epochs=100, imgsz=640, device=0)
```

## Onde ficam os resultados

Tudo é salvo em uma pasta `runs/detect/` do Colab. O caminho exato é impresso ao final do treino e guardado em `results.save_dir`.

| Arquivo | Conteúdo |
|---|---|
| `weights/best.pt` | Melhor modelo, escolhido pela métrica de validação |
| `weights/last.pt` | Modelo da última época |
| `results.png` | Curvas de loss e métricas por época |
| `confusion_matrix.png` | Matriz de confusão (acertos e erros por classe) |
| `confusion_matrix_normalized.png` | Matriz de confusão em proporções |
| `PR_curve.png` | Curva Precisão × Recall por classe |
| `F1_curve.png` | F1 em função da confiança (ajuda a escolher o `conf`) |
| `val_batch*_pred.jpg` | Exemplos de previsões nas imagens avaliadas |
| `best.onnx` | Modelo exportado (normalmente fica na pasta `weights/`) |

> O Colab apaga os arquivos ao fim da sessão. Copie a pasta de resultados para o Google Drive para não perdê-los:
> ```python
> !cp -r /content/runs "/content/drive/MyDrive/Colab Notebooks/Insect_Detection/"
> ```

## Usando o modelo treinado depois

Carregue o `best.pt` e rode em qualquer imagem:

```python
from ultralytics import YOLO

model = YOLO("caminho/para/weights/best.pt")
resultados = model.predict("minha_foto.jpg", conf=0.4, save=True)

for caixa in resultados[0].boxes:
    classe = resultados[0].names[int(caixa.cls)]
    print(classe, float(caixa.conf), caixa.xyxy.tolist())
```

## Como interpretar as métricas

| Métrica | O que mede |
|---|---|
| **Precisão (P)** | Das detecções feitas, quantas estavam corretas. Alta significa poucos falsos positivos |
| **Recall (R)** | Dos insetos que existiam, quantos foram encontrados. Alto significa poucos insetos perdidos |
| **IoU** | Sobreposição entre a caixa prevista e a caixa real |
| **mAP50** | Média da precisão média entre as classes, considerando acerto quando IoU ≥ 0,50 |
| **mAP50-95** | Média do mAP com IoU de 0,50 a 0,95. É mais rigorosa e exige caixas bem ajustadas |

Use o valor do **teste** como resultado final, pois ele vem de imagens que o modelo nunca viu nem usou para escolher pesos.

## Problemas comuns

| Problema | Possível causa e solução |
|---|---|
| `FileNotFoundError` ou "no images found" | Caminhos errados no `data.yaml`. Confira as pastas e use caminhos completos se necessário |
| Erro ao baixar `yolo26n.pt` | Versão antiga do Ultralytics. Rode `!pip install -U ultralytics` e reinicie o ambiente |
| `CUDA out of memory` | Reduza `batch` (por exemplo `batch=8`) ou `imgsz` |
| Treino muito lento | GPU não ativada. Confira em Ambiente de execução → Alterar tipo |
| Métricas muito baixas | Poucas épocas, anotações com erros ou classes muito parecidas. Teste mais épocas e revise o dataset |
| Pasta `valid` não encontrada | O `data.yaml` usa `val:` apontando para a pasta que, no seu dataset, pode se chamar `valid`. Os nomes precisam bater |

## Limitações e próximos passos

- Treino de apenas 10 épocas: treinar por mais tempo tende a melhorar os resultados.
- Conjunto de teste pequeno: os números têm margem de incerteza, e mais imagens dariam resultados mais confiáveis.
- Há falsos positivos em regiões de fundo, concentrados principalmente em Brown Plant Hopper e Rice Gall Midge. Incluir imagens de fundo sem insetos e revisar anotações pode ajudar.
- Teste em imagens reais de campo, com iluminação e fundos diferentes das do dataset.

## Tecnologias

- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)
- Python, PyTorch
- Google Colab e Google Drive
- ONNX (exportação)

## Licença e créditos
O dataset usado como referência está disponnivel para download no site Roboflow: baixe o pestdet2

Pest Detection Dataset (https://universe.roboflow.com/pestdet/pest-detection-yolo/dataset/2)
