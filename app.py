import gradio as gr
import pandas as pd
import pickle

with open("Logistic_model.pkl", "rb") as f:
    model = pickle.load(f)


try:
    columns = model.named_steps['preprocessor'].feature_names_in_.tolist()
except:
    columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age"
    ]

def predict_diabetes(*inputs):
    try:
        data = pd.DataFrame([inputs], columns=columns)
        pred = model.predict(data)[0]

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(data)[0][1]
            return f"Prediction: {pred} | Probability: {prob}"
        else:
            return f"Prediction: {pred}"

    except Exception as e:
        return "REAL ERROR  " + str(e)

inputs = [gr.Number(label=col, value=0) for col in columns]
outputs = gr.Textbox(label="Prediction")

gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs=outputs,
    title="Diabetes Prediction App (Debug Mode)"
).launch(share=True)
