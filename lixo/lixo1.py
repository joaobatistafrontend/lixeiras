import cv2
import mediapipe as mp
import math

# Inicialização
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Objeto inicial
obj_center = [320, 240]
obj_size = 60

while True:
    ret, frame = cap.read()
    if not ret: break
    h, w, _ = frame.shape
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(img_rgb)

    if res.multi_hand_landmarks:
        lm = res.multi_hand_landmarks[0].landmark
        x1, y1 = int(lm[mp_hands.HandLandmark.THUMB_TIP].x * w), int(lm[mp_hands.HandLandmark.THUMB_TIP].y * h)
        x2, y2 = int(lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * w), int(lm[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * h)

        dist = math.hypot(x2-x1, y2-y1)
        pinch_threshold = 40

        if dist < pinch_threshold:
            obj_center = [(x1 + x2)//2, (y1 + y2)//2]

        mp_draw.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

    # Desenhar o objeto (exemplo: quadrado)
    cx, cy = obj_center
    cv2.rectangle(frame, (cx - obj_size//2, cy - obj_size//2), (cx + obj_size//2, cy + obj_size//2), (0,255,0), -1)

    cv2.imshow("Pinch to move", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
