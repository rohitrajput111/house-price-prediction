import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib

print("Loading data...")
df = pd.read_csv('house_data.csv')
print(df.head())

X = df[['bedrooms', 'area_sqft', 'location']]
y = df['price_lakhs']

preprocessor = ColumnTransformer([
    ('onehot', OneHotEncoder(handle_unknown='ignore'), ['location']),
    ('num', 'passthrough', ['bedrooms', 'area_sqft'])
])

model = Pipeline([
    ('preprocess', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training model...")
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"Model R2 Score: {score:.2f}")

joblib.dump(model, 'house_price_model.pkl')
print("Model saved as house_price_model.pkl")