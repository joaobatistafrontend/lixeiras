import cv2
import numpy as np

video = cv2.VideoCapture(0)
video.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

window_name = "Filled Red Circle"

while True:
    ret, frame = video.read()
    if not ret:
        break

    # LADO ESQUERDO
    # Círculo
    cv2.circle(frame, center=(150, 150), radius=40, color=(0, 0, 255), thickness=-1)
    # Quadrado abaixo do círculo
    cv2.rectangle(frame, (110, 210), (190, 290), (0, 255, 0), thickness=-1)
    # Triângulo abaixo do quadrado
    pts = np.array([[150, 310], [110, 370], [190, 370]], np.int32)
    cv2.fillPoly(frame, [pts], (255, 0, 0))

    # LADO DIREITO
    # Círculo
    cv2.circle(frame, center=(1130, 150), radius=40, color=(0, 0, 255), thickness=-1)
    # Quadrado abaixo do círculo
    cv2.rectangle(frame, (1090, 210), (1170, 290), (0, 255, 0), thickness=-1)
    # Triângulo abaixo do quadrado
    pts2 = np.array([[1130, 310], [1090, 370], [1170, 370]], np.int32)
    cv2.fillPoly(frame, [pts2], (255, 0, 0))

    cv2.imshow(window_name, frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC para sair
        break

video.release()
cv2.destroyAllWindows()
