#observação: o arqivo está como .py mas ele foi feito para o colab então mude para .ipynb

import cv2
from ultralytics import YOLO
from IPython.display import Image, display

MODELO = "/content/drive/MyDrive/Colab Notebooks/insetos_best.pt"   # cópia salva no Drive
caminho = "/content/drive/MyDrive/Colab Notebooks/Insect_Detection/manada-insetos.jpg"  #trocar manada-insetor pela imagem que você quer classificar

model = YOLO(MODELO)

r = model(caminho, conf=0.4, verbose=False)[0]
cv2.imwrite("/content/insetos_detectada.jpg", r.plot())

print(len(r.boxes), "inseto(s) detectado(s)")
display(Image("/content/insetos_detectada.jpg"))
