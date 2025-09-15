from flask import Flask, render_template, request, redirect
from werkzeug.utils import secure_filename
import pandas as pd
import os
from PIL import Image, ImageFilter
import cv2
import numpy as np

#from DR_VGG19 import DR_vgg_prediction
#from VGG_predict import VGG_predict

app = Flask(__name__)

MY_FOLDER = os.path.join('static','images')
t='static\training.csv'
filename=''
feature=[]
@app.route('/')
def home():
    msg = ''
    return render_template('home.html', msg=msg)

@app.route('/inputimage',methods=['GET','POST'])
def inputimage():
    global feature
    msg = '#'
    global filename
    if request.method == 'POST':
        f = request.files['file']
        msg=f.filename
        filename=f.filename

        f.save(secure_filename(f.filename))



        # read
        img = cv2.imread('static/images/'+filename)
        cv2.imwrite('static/images/input.jpg', img)

        # to grayscale
        rgb_image = img
        green_image = rgb_image.copy()
        green_image[:, :, 0] = 0
        green_image[:, :, 2] = 0
        gray_image = cv2.cvtColor(green_image, cv2.COLOR_BGR2GRAY)
        cv2.imwrite('static/images/gray.jpg', green_image)

        # show
        cv2.imshow('grayimage', green_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        print(gray_image)
        # Importing Image and ImageFilter module from PIL package


        # creating a image object
        im1 = Image.open(r"static/images/gray.jpg")


        # applying the median filter
        im2 = im1.filter(ImageFilter.MedianFilter(size=3))
        image_data = np.asarray(im2)

        ret, thresh1 = cv2.threshold(gray_image, np.mean(gray_image), 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        feature=image_data
        im2.show()
        from segment import exudatesExtract
        exudatesExtract('static/images/input.jpg', 'static/images/segment.jpg')
        # save
        cv2.imwrite('static/images/input.jpg', img)
        cv2.imwrite('static/images/gray.jpg', gray_image)
        cv2.imwrite('static/images/filter.jpg', image_data)
        cv2.imwrite('static/images/segment.jpg',thresh1)
    return render_template('inputimage.html', msg=msg, feature=feature)

@app.route('/preprocess',methods=['GET','POST'])
def preprocess():
    msg = ''
    return render_template('preprocess.html', msg=msg)

@app.route('/segmentation',methods=['GET','POST'])
def segmentation():
    msg = ''
    return render_template('segmentation.html', msg=msg)

@app.route('/features',methods=['GET','POST'])
def features():
    global feature
    msg = ''
    return render_template('features.html', msg=msg, feature=feature)

@app.route('/classification',methods=['GET','POST'])
def classification():
    msg = ''
    global filename
    '''
    #msg = DR_vgg_prediction()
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
                                                                        image_size=(img_height, img_width),
                                                                        batch_size=batch_size
                                                                        )

    target_names = training_data.class_names
    print(target_names)

    def run(source=None):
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
        return output_class
    '''
    from heart_retina.VGG_predict import VGG_predict
    pred = VGG_predict(filename)
    disease=''
    if pred==0:
        disease = "NO HEART DISEASE "
    elif pred==1:
        disease ="Mild"
    elif pred==2:
        disease ="Moderate"
    else:
        disease ="Severe"

    return render_template('classification.html', disease=disease)

@app.route('/comparison', methods=['GET', 'POST'])
def comparison():
    return render_template('comparison.html')

if __name__ == '__main__':
    app.run(host="0.0.0.0",port=5005,debug=True)
