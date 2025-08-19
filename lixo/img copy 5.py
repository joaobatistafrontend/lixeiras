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

# Caminhos das imagens de lixos (lado esquerdo)
img_lixos_json = {
    'plastico': [
        r'F:\mediapipe\lixo\lixos\garrafinha.png',
        r'F:\mediapipe\lixo\lixos\garrafas.png'
    ],
    'metal': [
        r'F:\mediapipe\lixo\lixos\lata.png',
        r'F:\mediapipe\lixo\lixos\latas.png'
    ],
    'organico': [
        r'F:\mediapipe\lixo\lixos\banana.png',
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
img_width, img_height = 150, 120
img_widths, img_heights = 75, 60

# Carrega imagens dos lixos
imgs_lixo = []
positions_lixo = []
categorias_lixo = []

i = 0
for categoria, lista_imgs in img_lixos_json.items():
    for path in lista_imgs:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print(f"Erro ao carregar {path}")
            exit()
        img = cv2.resize(img, (img_widths, img_heights))
        imgs_lixo.append(img)
        positions_lixo.append([20, 50 + i * (img_heights + 10)])
        categorias_lixo.append(categoria)
        i += 1

# Carrega imagens das categorias (lado direito)
imgs_categoria = []
positions_categoria = []
for idx, (categoria, path) in enumerate(img_paths_json.items()):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Erro ao carregar {path}")
        exit()
    img = cv2.resize(img, (img_width, img_height))
    imgs_categoria.append(img)
    x = 1280 - img_width - 20
    y = 50 + idx * (img_height + 10)
    positions_categoria.append([x, y])

# Variáveis para rastrear imagem sendo arrastada e acerto
selected_index = None
acertou = False
acertou_timer = 0

# Loop principal
while True:
    ret, frame = video.read()
    if not ret:
        break

    # Detecta mãos
    hands, _ = detector.findHands(frame, draw=True)

    # ========== DESENHA LIXOS DO LADO ESQUERDO ==========
    for i, (x, y) in enumerate(positions_lixo):
        if categorias_lixo[i] is None:
            continue  # Não desenha se foi removido
        img = imgs_lixo[i]
        if y + img_heights > frame.shape[0]:
            continue
        roi = frame[y:y+img_heights, x:x+img_widths]
        if roi.shape[0:2] != (img_heights, img_widths):
            continue
        if img.shape[2] == 4:
            b, g, r, a = cv2.split(img)
            alpha = a / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * img[:, :, c] + (1 - alpha) * roi[:, :, c]).astype(np.uint8)
        else:
            roi[:] = img

    # ========== DESENHA CATEGORIAS DO LADO DIREITO ==========
    for i, img in enumerate(imgs_categoria):
        x, y = positions_categoria[i]
        if y + img_height > frame.shape[0]:
            continue
        roi = frame[y:y+img_height, x:x+img_width]
        if roi.shape[0:2] != (img_height, img_width):
            continue
        if img.shape[2] == 4:
            b, g, r, a = cv2.split(img)
            alpha = a / 255.0
            for c in range(3):
                roi[:, :, c] = (alpha * img[:, :, c] + (1 - alpha) * roi[:, :, c]).astype(np.uint8)
        else:
            roi[:] = img

    # ========== DETECÇÃO DE PINÇA E VERIFICAÇÃO ==========
    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        ix, iy = lmList[8][0], lmList[8][1]  # Indicador
        px, py = lmList[4][0], lmList[4][1]  # Polegar
        distance, _, _ = detector.findDistance((ix, iy), (px, py), frame)

        if distance < 40:
            cv2.putText(frame, "PINÇA!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            if selected_index is None:
                for i, (x, y) in enumerate(positions_lixo):
                    if categorias_lixo[i] is None:
                        continue
                    if x < ix < x + img_widths and y < iy < y + img_heights:
                        selected_index = i
                        break
            else:
                positions_lixo[selected_index] = [ix - img_widths // 2, iy - img_heights // 2]
        else:
            # Solta a imagem se os dedos abrirem
            if selected_index is not None:
                # Verifica se está sobre alguma lixeira
                lixo_categoria = categorias_lixo[selected_index]
                lixo_x, lixo_y = positions_lixo[selected_index]
                for idx, (cat_x, cat_y) in enumerate(positions_categoria):
                    if (cat_x < lixo_x < cat_x + img_width and
                        cat_y < lixo_y < cat_y + img_height):
                        categoria_nome = list(img_paths_json.keys())[idx]
                        if categoria_nome == lixo_categoria:
                            acertou = True
                            acertou_timer = 30  # frames para mostrar mensagem
                            categorias_lixo[selected_index] = None  # Remove lixo
                        break
                selected_index = None

    # Mostra alerta de acerto
    if acertou:
        cv2.putText(frame, "Acertou!", (500, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
        acertou_timer -= 1
        if acertou_timer <= 0:
            acertou = False

    # Mostra o frame
    cv2.imshow(window_name, frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Libera