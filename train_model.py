import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle


df = pd.read_csv('house_data.csv')
print(df.head())
print(df.info())
print(df.shape)

x = df.drop(columns='price')
y = df['price']

x_train, x_test, y_train, y_test, = train_test_split(
    x, y, random_state=42, test_size=0.2)

numerical_columns = [
    "Area",
    "bedrooms",
    "bathrooms",
    "Age"
]

categorical_columns = [
    "Location"
]


preprocessing = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns)
    ]

)

pipeline = Pipeline(
    steps=[
        ("preprocessing", preprocessing),
        ("model", RandomForestRegressor(n_estimators=100, random_state=42))
    ]
)

pipeline.fit(x_train, y_train)
print("Model train successfully")

y_pred = pipeline.predict(x_test)

mae = mean_absolute_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

print("MAE:", mae)
print("R2 Score:", r2)

with open("house_pipeline.pk1", "wb") as file:
    pickle.dump(pipeline, file)

print("Pipline exported successfully")
