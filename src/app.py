import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import classification_report
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from tensorflow.keras.models import load_model 

st.title("Fraud Detection App")

# --- Load Models ---
models = {
    "Random Forest": joblib.load("../dump/rf_best.pkl"),
    "KNN": joblib.load("../dump/knn_best.pkl"),
    "NN - OverSample (SMOTE)": load_model("../dump/nn_oversample.h5")
}

# --- Load Default Test Set ---
Xtest_default = joblib.load("../dump/original_Xtest.pkl")
ytest_default = joblib.load("../dump/original_ytest.pkl")

# --- Upload File ---
uploaded_file = st.file_uploader("Upload test dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    test_df = pd.read_csv(uploaded_file)
    Xtest = test_df.drop("Class", axis=1, errors="ignore").values
    ytest = test_df["Class"].values if "Class" in test_df.columns else None
    st.success(" Custom test dataset loaded.")
else:
    Xtest, ytest = Xtest_default, ytest_default
    st.info(" Using default saved test set.")

# --- Choose Model ---
model_choice = st.selectbox("Choose a model", list(models.keys()))
model = models[model_choice]

# --- Run Prediction ---

if st.button("Run Prediction"):
    if "NN" in model_choice:  # neural network
        y_pred = model.predict(Xtest)

        # ✅ Fix: handle binary vs multiclass outputs
        if y_pred.ndim == 1:  
            y_pred = (y_pred > 0.5).astype(int)
        elif y_pred.shape[1] == 1:  
            y_pred = (y_pred > 0.5).astype(int).reshape(-1)
        else:  
            y_pred = np.argmax(y_pred, axis=1)

    else:  # sklearn models
        y_pred = model.predict(Xtest)

    # --- Show Evaluation ---
    if ytest is not None:
        # Get classification report as dict
        report_dict = classification_report(ytest, y_pred, digits=4, output_dict=True)
        report_df = pd.DataFrame(report_dict).transpose()

        st.subheader(f"Classification Report - {model_choice}")
        st.dataframe(report_df.style.background_gradient(cmap="Blues"))

        # --- Plot heatmap of precision, recall, f1-score ---
        st.subheader("Heatmap")
        plt.figure(figsize=(8, 4))
        sns.heatmap(report_df.iloc[:-1, :-1], annot=True, cmap="Blues", fmt=".2f")
        st.pyplot(plt)
# To run this app, use the command: