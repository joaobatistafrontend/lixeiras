import cv2 
 
# Caminho da imagem
path = r'F:\mediapipe\lixo\img.png'
 
# Lê a imagem
image = cv2.imread(path)

# Verifica se a imagem foi carregada com sucesso
if image is None:
    print("Erro ao carregar a imagem!")
    exit()

# Nome da janela
window_name = 'Image'

# Coordenadas do retângulo
start_point = (5, 5)
end_point = (220, 220)

# Cor azul em BGR e espessura da linha
color = (255, 0, 0)
thickness = 2

# Desenha o retângulo
image = cv2.rectangle(image, start_point, end_point, color, thickness)

# Exibe a imagem
cv2.imshow(window_name, image)

# Espera pressionar uma tecla
cv2.waitKey(0)

# Fecha todas as janelas
cv2.destroyAllWindows()
