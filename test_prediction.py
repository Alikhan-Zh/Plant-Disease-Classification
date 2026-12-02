
from PIL import Image
from model import predict_image

image = Image.open("test_leaf.jpg")

result = predict_image(image)

print("Prediction:")
print(result)
