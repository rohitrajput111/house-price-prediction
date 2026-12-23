import joblib
import pandas as pd

model = joblib.load('house_price_model.pkl')

print("=== House Price Predictor ===")
print("Available locations: Delhi, Mumbai, Bangalore, Pune")

while True:
    try:
        bedrooms = int(input("\nNumber of bedrooms: "))
        area = float(input("Area in sqft: "))
        location = input("Location: ").strip()

        input_data = pd.DataFrame({
            'bedrooms': [bedrooms],
            'area_sqft': [area],
            'location': [location]
        })

        predicted_price = model.predict(input_data)[0]
        print(f"\n>>> Estimated Price: ₹{predicted_price:.2f} Lakhs")

        again = input("\nPredict another? y/n: ").lower()
        if again!= 'y':
            break

    except Exception as e:
        print(f"Error: {e}")