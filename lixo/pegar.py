import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector


video = cv2.VideoCapture(0)
video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
detector = HandDetector(detectionCon=0.8, maxHands=1)

img_lixos_json = {
    'plastico' : r'F:\mediapipe\lixo\lixos\garrafinha.png',
    'plastico' : r'F:\mediapipe\lixo\lixos\garrafas.png',
    'metal' : r'F:\mediapipe\lixo\lixos\lata.png',
    'metal' : r'F:\mediapipe\lixo\lixos\latas.png',
    'metal' : r'F:\mediapipe\lixo\lixos\banana.png',
    'organico' : r'F:\mediapipe\lixo\lixos\osso.png',
    'papel' : r'F:\mediapipe\lixo\lixos\papel.png',
    'papel' : r'F:\mediapipe\lixo\lixos\papelao.png',
}
img_paths_json = {
    'organico' : r'F:\mediapipe\lixo\sem\organicof.png',
    'metal' : r'F:\mediapipe\lixo\sem\metalf.png',
    'papel' : r'F:\mediapipe\lixo\sem\papelf.png',
    'plastico' : r'F:\mediapipe\lixo\sem\platicof.png'
    }

imgs_lixo = []
img = []
positions_lixo = []
selected_index = None

img_width, img_height = 150, 120
img_widths, img_heights = 75, 60

def draw_lixo(img_lixos_json):
    for i, (key, value) in enumerate(img_lixos_json.items()):
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img is None:
            print(f"Erro ao carregar {value}")
            exit()
        img = cv2.resize(img, (img_widths, img_heights))
        imgs_lixo.append(img)

        positions_lixo.append([20, 50 + i * (img_heights + 10)])

def draw_lixeiras(img_paths_json):
    for i, (key, value) in enumerate(img_lixos_json.items()):
        img = cv2.imread(value, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Erro ao carregar {value}")
            exit()
        img = cv2.resize(img, (img_widths, img_heights))
        imgs_lixo.append(img)
        positions_lixo.append([20, 50 + i * (img_heights + 10)])

draw_lixeiras(img_paths_json)
draw_lixo(img_lixos_json)
window_name = "Webcam + Imagens"

while True:
    ret, frame = video.read()
    if not ret:
        break

    # Detecta mãos
    hands, _ = detector.findHands(frame, draw=True)

    # ========== DESENHA LIXOS DO LADO ESQUERDO ==========
    for i, (x, y) in enumerate(positions_lixo):
        img = imgs_lixo[i]
        h, w, _ = img.shape

        roi = frame[y:y+img_heights, x:x+img_widths]
        if roi.shape[0:2] != (img_heights, img_widths):
            continue

        # Verifica se a imagem tem canal alfa (transparência)
        if img.shape[2] == 4:  # imagem com alpha
            b, g, r, a = cv2.split(img)
            alpha = a / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * img[:, :, c] + (1 - alpha) * roi[:, :, c]).astype(np.uint8)
        else:
            roi[:] = img


    # ========== DESENHA CATEGORIAS DO LADO DIREITO ==========
