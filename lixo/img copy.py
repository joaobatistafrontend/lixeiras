import cv2
import numpy as np

# Inicializa webcam
video = cv2.VideoCapture(0)
video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

window_name = "Webcam + 4 imagens"

# Caminhos das 4 imagens
     = [
    r'F:\mediapipe\lixo\organicof.png',
    r'F:\mediapipe\lixo\metalf.png',
    r'F:\mediapipe\lixo\papelf.png',
    r'F:\mediapipe\lixo\platicof.png'
]

# Carrega imagens e redimensiona
imgs = []
img_width, img_height = 150, 120  # tamanho das imagens exibidas


for path in img_paths:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)  # Carrega com canal alpha
    if img is None:
        print(f"Erro ao carregar {path}")
        exit()
    img = cv2.resize(img, (img_width, img_height))
    imgs.append(img)

while True:
    ret, frame = video.read()
    if not ret:
        break

    # Desenhos lado esquerdo (sua estrutura)
    cv2.circle(frame, center=(150, 150), radius=40, color=(0, 0, 255), thickness=-1)
    cv2.rectangle(frame, (110, 210), (190, 290), (0, 255, 0), thickness=-1)
    pts = np.array([[150, 310], [110, 370], [190, 370]], np.int32)
    cv2.fillPoly(frame, [pts], (255, 0, 0))

    # Agora vamos colocar as imagens no lado direito, uma embaixo da outra
    start_x = frame.shape[1] - img_width - 20  # margem de 20px da borda direita
    start_y = 50  # distância do topo para o primeiro img



    for i, img in enumerate(imgs):
        y = start_y + i * (img_height + 10)
        roi = frame[y:y+img_height, start_x:start_x+img_width]

        if img.shape[2] == 4:  # Se tiver canal alpha
            # Separa canais BGR e alpha
            b, g, r, a = cv2.split(img)
            alpha_mask = a / 255.0
            alpha_inv = 1.0 - alpha_mask

            # Aplica a mistura com o frame
            for c in range(3):  # BGR
                roi[:, :, c] = (alpha_mask * img[:, :, c] + alpha_inv * roi[:, :, c]).astype(np.uint8)
        else:
            roi[:] = img  # Se não tiver alpha, copia direto


    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()
