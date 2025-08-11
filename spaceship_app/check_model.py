# check_model.py
import joblib, pandas as pd

# 1) Load the exact pipeline your app loads
pipe = joblib.load("spaceship_model.joblib")

# 2) Enter the SAME values you use in the app (example = your Test Case 1)
row = pd.DataFrame([{
    "Age": 27,
    "RoomService": 0, "FoodCourt": 0, "ShoppingMall": 0, "Spa": 0, "VRDeck": 0,
    "CabinNum": 0,
    # IMPORTANT: TotalSpend must equal the sum of the five spends
    "TotalSpend": 0 + 0 + 0 + 0 + 0,
    "FamilySize": 1,
    "HomePlanet": "Earth",
    "CryoSleep": True,
    "Destination": "TRAPPIST-1e",
    "VIP": False,
    "Deck": "A",
    "Side": "P",
}])

# 3) Predict with the pipeline (this includes preprocessing)
pred = pipe.predict(row)[0]
print("Prediction (Transported):", bool(pred))

# 4) Probability (if the model supports it)
if hasattr(pipe.named_steps["clf"], "predict_proba"):
    # For some sklearn models in a Pipeline, call predict_proba on the transformed features:
    X = pipe.named_steps["prep"].transform(row)
    proba_true = pipe.named_steps["clf"].predict_proba(X)[0][1]
    print("Probability Transported=True:", round(float(proba_true), 4))
else:
    print("This model doesn’t provide probabilities.")
