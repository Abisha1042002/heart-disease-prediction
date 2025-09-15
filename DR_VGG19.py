import warnings

import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Dense

K.clear_session()
def DR_vgg_prediction(filename='input.jpg',base_dir_train = "./dataset/train",base_dir_test = "./dataset/test"):
    ## Defining batch specfications
    batch_size = 100
    img_height = 250
    img_width = 250
    base_dir_train = "./dataset/train"
    training_data = tf.keras.preprocessing.image_dataset_from_directory(base_dir_train,
        seed=42,
        image_size= (img_height, img_width),
        batch_size=batch_size
    )
    base_dir_test = "./dataset/train"

    validation_data = tf.keras.preprocessing.image_dataset_from_directory(base_dir_test,
        seed=42,
        image_size= (img_height, img_width),
        batch_size=batch_size
    )

    target_names = training_data.class_names
    print(target_names)
    model = Sequential()


    resnet_model = Sequential()

    pretrained_model= tf.keras.applications.vgg19.VGG19(include_top=False,
                       input_shape=(250,250,3),
                       pooling='avg',classes=5,
                       weights='imagenet')
    for layer in pretrained_model.layers:
            layer.trainable=False

    resnet_model.add(pretrained_model)
    resnet_model.add(Flatten())
    resnet_model.add(Dense(512, activation='relu'))
    resnet_model.add(Dense(len(target_names), activation='softmax'))

    print(resnet_model.summary())

    #resnet_model.compile(optimizer=Adam(learning_rate=0.001),loss='categorical_crossentropy',metrics=['accuracy'])
    resnet_model.compile(optimizer='adam',loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    e=10
    history = resnet_model.fit(
      training_data,
      validation_data=validation_data,
      epochs=10
    )

    fig1 = plt.gcf()
    plt.plot(history.history['accuracy'])
    plt.plot(history.history['val_accuracy'])
    plt.axis(ymin=0.4,ymax=1)
    plt.grid()
    plt.title('Model Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epochs')
    plt.legend(['train', 'validation'])
    plt.show()

    plt.plot(history.history['loss'])
    plt.plot(history.history['val_loss'])
    plt.grid()
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epochs')
    plt.legend(['train', 'validation'])
    plt.show()

    import cv2
    image=cv2.imread(filename)

    image_resized= cv2.resize(image, (img_height,img_width))
    image=np.expand_dims(image_resized,axis=0)
    print(image.shape)
    pred=resnet_model.predict(image)
    print(pred)
    output_class=target_names[np.argmax(pred)]
    print("The predicted class is", output_class)
    return output_class

DR_vgg_prediction()
