from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

# Load model
model = load_model("model_daun.h5")

# Gambar yang akan diuji
img_path = "test.jpg"

img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

hasil = model.predict(img_array)

if hasil[0][0] > 0.5:
    print("Daun Mati")
else:
    print("Daun Hidup")