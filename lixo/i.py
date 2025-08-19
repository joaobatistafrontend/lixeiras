import cv2


img_width, img_height = 150, 120
positions_lixo = []
imgs_lixo = []
img_paths_json = {
    'organico' : r'F:\mediapipe\lixo\sem\organicof.png',
    'metal' : r'F:\mediapipe\lixo\sem\metalf.png',
    'papel' : r'F:\mediapipe\lixo\sem\papelf.png',
    'plastico' : r'F:\mediapipe\lixo\sem\platicof.png'
}

for inkey, value in img_paths_json.items():
    img = cv2.imread(value, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Erro ao carregar {value}")
        exit()
    img = cv2.resize(img, (img_width, img_height))
    imgs_lixo.append(img)

    positions_lixo.append([20, 50 + inkey * (img_heights + 10)])
    