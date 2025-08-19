import cv2
import numpy as np
from cvzone.HandTrackingModule import HandDetector

# Inicializa o detector de mãos
detector = HandDetector(detectionCon=0.8, maxHands=1)

# Inicializa webcam
video = cv2.VideoCapture(0)
video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

window_name = "Webcam + Imagens"

# Imagens dos lixos (lado esquerdo), organizados por categoria
img_lixos_json = {
    'plastico': [
        r'F:\mediapipe\lixo\lixos\garrafinha.png',
        r'F:\mediapipe\lixo\lixos\garrafas.png'
    ],
    'metal': [
        r'F:\mediapipe\lixo\lixos\lata.png',
        r'F:\mediapipe\lixo\lixos\latas.png',
        r'F:\mediapipe\lixo\lixos\banana.png'
    ],
    'organico': [
        r'F:\mediapipe\lixo\lixos\osso.png'
    ],
    'papel': [
        r'F:\mediapipe\lixo\lixos\papel.png',
        r'F:\mediapipe\lixo\lixos\papelao.png'
    ]
}

# Caminhos das imagens das categorias (lado direito)
img_paths_json = {
    'organico': r'F:\mediapipe\lixo\sem\organicof.png',
    'metal': r'F:\mediapipe\lixo\sem\metalf.png',
    'papel': r'F:\mediapipe\lixo\sem\papelf.png',
    'plastico': r'F:\mediapipe\lixo\sem\platicof.png'
}

# Tamanho das imagens
img_width, img_height = 150, 120     # categorias (lado direito)
img_widths, img_heights = 75, 80     # lixo (lado esquerdo)

# === Carrega imagens dos lixos ===
imgs_lixo = []
positions_lixo = []  # Lista com posições (x, y) dos lixos

for categoria, paths in img_lixos_json.items():
    for i, value in enumerate(paths):
        img = cv2.imread(value, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Erro ao carregar {value}")
            exit()
        img = cv2.resize(img, (img_widths, img_heights))
        imgs_lixo.append(img)

        # Posição inicial no lado esquerdo
        index = len(imgs_lixo) - 1
        positions_lixo.append([20, 50 + index * (img_heights + 10)])

# === Carrega imagens das categorias (lado direito) ===
imgs_categorias = []

for key, value in img_paths_json.items():
    img = cv2.imread(value, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Erro ao carregar {value}")
        exit()
    img = cv2.resize(img, (img_width, img_height))
    imgs_categorias.append(img)

# Variável para rastrear imagem sendo arrastada
selected_index = None

# Loop principal
while True:
    ret, frame = video.read()
    if not ret:
        break

    # Detecta mãos
    hands, _ = detector.findHands(frame, draw=True)

    # === DESENHA LIXOS DO LADO ESQUERDO ===
    for i, (x, y) in enumerate(positions_lixo):
        if i >= len(imgs_lixo):
            continue

        img = imgs_lixo[i]
        if y + img_heights > frame.shape[0]:
            continue

        roi = frame[y:y+img_heights, x:x+img_widths]
        if roi.shape[0:2] != (img_heights, img_widths):
            continue

        if img.shape[2] == 4:  # imagem com canal alpha
            b, g, r, a = cv2.split(img)
            alpha = a / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * img[:, :, c] + (1 - alpha) * roi[:, :, c]).astype(np.uint8)
        else:
            roi[:] = img

    # === DESENHA CATEGORIAS DO LADO DIREITO ===
    start_x = frame.shape[1] - img_width - 20
    start_y = 50
    for i, img in enumerate(imgs_categorias):
        y = start_y + i * (img_height + 10)
        if y + img_height > frame.shape[0]:
            continue
        roi = frame[y:y+img_height, start_x:start_x+img_width]
        if roi.shape[0:2] != (img_height, img_width):
            continue

        if img.shape[2] == 4:
            b, g, r, a = cv2.split(img)
            alpha = a / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * img[:, :, c] + (1 - alpha) * roi[:, :, c]).astype(np.uint8)
        else:
            roi[:] = img

    # === DETECÇÃO DE PINÇA (dedo indicador + polegar) ===
    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        ix, iy = lmList[8][0], lmList[8][1]  # Indicador
        px, py = lmList[4][0], lmList[4][1]  # Polegar
        distance, _, _ = detector.findDistance((ix, iy), (px, py), frame)

        if distance < 40:
            cv2.putText(frame, "PINÇA!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Se ainda não está segurando nada
            if selected_index is None:
                for i, (x, y) in enumerate(positions_lixo):
                    if x < ix < x + img_widths and y < iy < y + img_heights:
                        selected_index = i  # Seleciona a imagem
                        break
            else:
                # Atualiza a posição da imagem selecionada com o dedo
                positions_lixo[selected_index] = [ix - img_widths // 2, iy - img_heights // 2]
        else:
            selected_index = None  # Solta a imagem

    # Mostra o frame
    cv2.imshow(window_name, frame)

    # Sai ao pressionar ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Libera recursos
video.release()
cv2.destroyAllWindows()
