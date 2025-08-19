import cv2
import mediapipe as mp
import math

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# 4. Definindo o objeto a ser movido
obj_center = [120, 240]  # coordenadas iniciais (centro da tela)
obj_size = 60           # tamanho do objeto desenhado

while True:
    ret, frame = cap.read()
    if not ret: break  # se não capturar, interrompe
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 5. Processa frame com MediaPipe para obter landmarks da mão
    res = hands.process(img_rgb)

    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0].landmark

        # 6. Extrai posição do polegar e indicador
        x1 = int(lm[mp_hands.HandLandmark.THUMB_TIP].x * w)
        y1 = int(lm[mp_hands.HandLandmark.THUMB_TIP].y * h)
        x2 = int(lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * w)
        y2 = int(lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * h)

        # 7. Calcula a distância entre os dedos
        dist = math.hypot(x2 - x1, y2 - y1)
        pinch_threshold = 40  # distância limite para considerar "pegou"

        # 8. Se estiver "pinchando", move o objeto
        if dist < pinch_threshold:
            obj_center = [(x1 + x2)//2, (y1 + y2)//2]

        # 9. Desenha as conexões da mão (opcional)
        mp_draw.draw_landmarks(frame, res.multi_hand_landmarks[0],
                               mp_hands.HAND_CONNECTIONS)

    # 10. Desenha o objeto — aqui um quadrado verde
    cx, cy = obj_center
    cv2.rectangle(frame,
                  (cx - obj_size//2, cy - obj_size//2),
                  (cx + obj_size//2, cy + obj_size//2),
                  (0, 255, 0), -1)

    # 11. Exibe o vídeo
    cv2.imshow("Pinch to move", frame)

    # 12. Finaliza com Esc
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
