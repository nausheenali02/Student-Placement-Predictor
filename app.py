from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)
CORS(app)

# --- 1. Load Model and Features ---
try:
    model = joblib.load("placement_model.pkl")
    # We force the features into a standard list of strings immediately
    model_features = [str(f) for f in joblib.load("model_features.pkl")]
    print(f"✅ Successfully loaded {len(model_features)} features.")
except Exception as e:
    print(f"❌ Critical Error loading model files: {e}")

# --- 2. Serve the UI ---
@app.route("/")
def home():
    return render_template("index.html")

# --- 3. Prediction Logic ---
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data received"}), 400

        # --- STEP A: Create a clean Slate ---
        # Initialize a DataFrame with all 38 columns as 0.0
        input_df = pd.DataFrame(0.0, index=[0], columns=model_features)

        # --- STEP B: Map Input Data ---
        # We only take keys that exist in our 38 features.
        # This automatically ignores 'day', 'hour_of_day', etc.
        for key, value in data.items():
            if key in model_features:
                input_df.at[0, key] = value
            else:
                # This helps you see in terminal which keys are being rejected
                print(f"Skipping junk feature: {key}")

        # --- STEP C: Re-order & Clean ---
        # This ensures the model gets exactly the columns it saw during training
        input_df = input_df[model_features]

        # --- STEP D: Predict ---
        prediction = int(model.predict(input_df)[0])
        
        # Handle Probability
        try:
            prob_array = model.predict_proba(input_df)[0]
            probability = prob_array[1] # Probability of 'Placed'
            prob_text = f"{round(float(probability) * 100, 2)}%"
        except:
            prob_text = "N/A"

        # --- STEP E: Return Result ---
        return jsonify({
            "status": "Placed" if prediction == 1 else "Not Placed",
            "probability": f"Probability: {prob_text}"
        })

    except Exception as e:
        import traceback
        traceback.print_exc() # Prints detailed error in your terminal
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
