import imageio
import tensorflow
from tensorflow import keras
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.models import load_model
import tensorflow as tf

from PIL import Image
img_height = 250
img_width = 250
batch_size = 100
base_dir_train = "./dataset/train"
training_data = tf.keras.preprocessing.image_dataset_from_directory(base_dir_train,
    seed=42,
    image_size= (img_height, img_width),
    batch_size=batch_size
)

target_names = training_data.class_names
print(target_names)

def run(source = None):
    model = tensorflow.keras.models.load_model('VGGNetModel.hdf5')
    import cv2
    image = cv2.imread(source)

    image_resized = cv2.resize(image, (img_height, img_width))
    image = np.expand_dims(image_resized, axis=0)
    print(image.shape)
    pred = model.predict(image)
    print(pred)
    output_class = target_names[np.argmax(pred)]
    print("The predicted class is", output_class)

run(source='IDRiD_029.JPG')
