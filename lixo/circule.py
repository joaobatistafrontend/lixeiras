import cv2

path = r'F:\mediapipe\lixo\img.png'
src = cv2.imread(path)

cv2.circle(src, center=(50, 150), radius=25, color=(0, 0, 255), thickness=-1)
cv2.circle(src, center=(100, 150), radius=25, color=(0, 0, 0), thickness=-1)

cv2.imshow("Filled Red Circle", src)
cv2.waitKey(0)
cv2.destroyAllWindows()