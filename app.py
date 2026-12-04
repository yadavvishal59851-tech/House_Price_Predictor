import streamlit as st
import pickle
import pandas as pd

with open('house_pipeline.pk1', "rb") as file:
    model = pickle.load(file)

st.header("House price Predict")
new_house = pd.DataFrame({
    "Area": [3500],
    "bedrooms": [4],
    "bathrooms": [3],
    "Age": [2],
    "Location": ["Surat"]
})

area = st.number_input(label="Input area of House", min_value=100, max_value=4000)
bedrooms = st.number_input(label="Input bedrooms of House")
bathrooms = st.number_input(label="Input bathrooms of House")
Age = st.number_input(label="Input Age of House")
Location = st.radio('select location', ["Ahemdabad", "surat", "vadodara"])

new_house = pd.DataFrame({
    "Area": [area],
    "bedrooms": [bedrooms],
    "bathrooms": [bathrooms],
    "Age": [Age],
    "Location": ["Location"]
})


response = model.predict(new_house)
print(response)
st.write(response)
