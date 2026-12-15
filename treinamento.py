#observação: o arqivo está como .py mas ele foi feito para o colab então mude para .ipynb

#========Instalar a biblioteca Ultralytics===========
pip install ultralytics

#=========Pedir permissão ao drive para acessar o dataset===========
from google.colab import drive
drive.mount('/content/drive')

import os
print(os.listdir("/content/drive/MyDrive"))

#=======Bloco de treino=======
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
