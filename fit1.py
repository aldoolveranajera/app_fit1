import numpy as np
import streamlit as st
import pandas as pd
from sklearn import datasets
from sklearn.tree import DecisionTreeClassifier


st.write(''' # Predicción Fit ''')
st.image("fit.jpeg", caption="Sabremos como se encuentra tu salud")

st.header('Datos de evaluación')

def user_input_features():
  # Entrada
  Edad= st.number_input('Edad:', min_value=0, max_value=100, value = 1, step = 1)
  Altura= st.number_input('Altura:', min_value=0, max_value=200, value = 0, step = 1)
  Peso= st.number_input('Peso:', min_value=0, max_value=120, value = 0, step = 1)
  Latidos= st.number_input('Latidos:',min_value=0, max_value=120, value = 0, step = 1)
  Presion= st.number_input('Presión:', min_value=0, max_value=180, value = 0, step = 1)
  Descanso= st.number_input('Descanso:',min_value=0, max_value=12, value = 0, step = 1)
  Nutricion= st.number_input('Nutrición:', min_value=0, max_value=10, value = 0, step = 1)
  Actividad= st.number_input('Actividad:', min_value=0, max_value=5, value = 0, step = 1)
  Fuma= st.number_input('Fuma (No=0  y Sí=1):', min_value=0, max_value=1, value = 0, step = 1)
  Sexo= st.number_input('Genero (F=0  y M=1):', min_value=0, max_value=1, value = 0, step = 1)

  user_input_data = {'age': Edad,
                     'height_cm': Altura,
                     'weight_kg': Peso,
                     'heart_rate': Latidos,
                     'blood_pressure': Presion,
                     'sleep_hours': Descanso,
                     'nutrition_quality': Nutricion,
                     'activity_index':Actividad,
                     'smokes':Fuma,
                     'gender':Sexo}

  features = pd.DataFrame(user_input_data, index=[0])

  return features

df = user_input_features()

fit =  pd.read_csv('fit.csv', encoding='latin-1')
X = fit.drop(columns='is_fit')
Y = fit['is_fit']

classifier = DecisionTreeClassifier(max_depth=6, criterion='gini', min_samples_leaf=25, max_features=8, random_state=1615252)
classifier.fit(X, Y)

prediction = classifier.predict(df)

st.subheader('Predicción')
if prediction == 0:
  st.write('No estas en forma')
elif prediction == 1:
  st.write('Estas en forma')
else:
  st.write('Sin predicción')
