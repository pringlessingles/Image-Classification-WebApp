
import streamlit as st
import tensorflow as tf
import numpy as np

#Model Prediction Function. Will later be called when a button is pressed
def model_prediction(test_image):
    model = tf.keras.models.load_model("trained_model.keras")
    #Subsequent code is preprocessing given images to the correct format for the model
    image = tf.keras.preprocessing.image.load_img(test_image,target_size=(128,128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr]) #convert single image to batch
    predictions = model.predict(input_arr)
    return np.argmax(predictions) #return index of max element


st.header("Fruit and Vegetable Recognition App")
test_image = st.file_uploader("Choose an Image:")
if(st.button("Show Image")):
        st.image(test_image,width=4,use_column_width=True)
#Predict button
if(st.button("Predict")):
        st.write("Our Prediction")
        result_index = model_prediction(test_image)
        #Reading Labels
        class_name = ['apple',
 'banana',
 'beetroot',
 'bell pepper',
 'cabbage',
 'capsicum',
 'carrot',
 'cauliflower',
 'chilli pepper',
 'corn',
 'cucumber',
 'eggplant',
 'garlic',
 'ginger',
 'grapes',
 'jalepeno',
 'kiwi',
 'lemon',
 'lettuce',
 'mango',
 'onion',
 'orange',
 'paprika',
 'pear',
 'peas',
 'pineapple',
 'pomegranate',
 'potato',
 'raddish',
 'soy beans',
 'spinach',
 'sweetcorn',
 'sweetpotato',
 'tomato',
 'turnip',
 'watermelon']
        st.balloons()
        st.success("Model is Predicting it's a(n) {}".format(class_name[result_index]))