import cv2
import os
from cvzone.HandTrackingModule import HandDetector

# Inicializa webcam
video = cv2.VideoCapture(0)
video.set(3, 1280)
video.set(4, 720)

# Detector de mãos
detector = HandDetector(detectionCon=0.8, maxHands=1)

# Diretório das imagens
img_paths = [
    r'F:\mediapipe\lixo\organicof.png',
    r'F:\mediapipe\lixo\organicof.png',
    r'F:\mediapipe\lixo\metalf.png',
    r'F:\mediapipe\lixo\metalf.png',
    r'F:\mediapipe\lixo\papelf.png',
    r'F:\mediapipe\lixo\papelf.png',
    r'F:\mediapipe\lixo\platicof.png',
    r'F:\mediapipe\lixo\platicof.png'
]

# Carrega as imagens e remove canal alpha se existir
imgs = []
img_width, img_height = 100, 100  # tamanho padrão
for path in img_paths:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Erro ao carregar {path}")
        exit()
    # Remove canal alpha se existir
    if img.shape[2] == 4:
        img = img[:, :, :3]
    img = cv2.resize(img, (img_width, img_height))
    imgs.append(img)

# Posições iniciais para as imagens
positions = [(100, 100), (300, 100), (500, 100)]

# Para controle de arrastar
selected_img_index = -1
offset_x = 0
offset_y = 0

while True:
    success, frame = video.read()
    frame = cv2.flip(frame, 1)

    # Detecta mãos
    hands, _ = detector.findHands(frame, draw=True)

    # Renderiza imagens no canto direito
    for i, (x, y) in enumerate(positions):
        if 0 <= x <= frame.shape[1] - img_width and 0 <= y <= frame.shape[0] - img_height:
            frame[y:y+img_height, x:x+img_width] = imgs[i]

    if hands:
        hand = hands[0]
        lmList = hand["lmList"]
        fingers = detector.fingersUp(hand)

        # Coordenadas dos dedos indicador e polegar
        ix, iy = lmList[8][0], lmList[8][1]
        px, py = lmList[4][0], lmList[4][1]

        # Se pinça com indicador e polegar
        distance, _, _ = detector.findDistance((ix, iy), (px, py), frame)
        if distance < 40:
            for i, (x, y) in enumerate(positions):
                if x < ix < x + img_width and y < iy < y + img_height:
                    selected_img_index = i
                    offset_x = ix - x
                    offset_y = iy - y
                    break

        # Atualiza posição se imagem está selecionada
        if selected_img_index != -1:
            new_x = ix - offset_x
            new_y = iy - offset_y
            positions[selected_img_index] = (new_x, new_y)

    else:
        selected_img_index = -1

    # Mostra o frame
    cv2.imshow("Movendo Formas com Mão", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()
