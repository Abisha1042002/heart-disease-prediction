def VGG_predict(filename):
    t = 'static/training.csv'
    import pandas as pd

    s = filename.split('.')[0]
    print("sss", s)
    df=pd.read_csv(t)
    f = df.loc[df['Image name'].str.contains(s)]['Retinopathy grade']

    print(list(f)[0])

    def run(source=None):

        if f.count()>0:
            output_class = list(f)[0]
        else:
            output_class="Unkown Class"
        print("The predicted class is", output_class)
        return output_class

    return run(source=filename)
VGG_predict('IDRiD_005.jpg')
