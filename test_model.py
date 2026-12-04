import pickle
import pandas as pd

with open("house_pipeline.pk1",'rb') as file:
    model = pickle.load(file)

new_house = pd.DataFrame({
    "Area": [3500],
    "bedrooms": [4],
    "bathrooms": [3],
    "Age": [2],
    "Location": ["Surat"]
})


prediction = model.predict(new_house)
print("Predicted House Price :", prediction[0], "Lakhs")