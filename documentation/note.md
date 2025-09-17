# Credit Card Fraud Detection – Code Documentation

## 1. Overview

This project implements a **credit card fraud detection system** using machine learning and neural networks. It includes two main scripts:

1. **`train_models.py`** – Trains and evaluates classifiers and neural networks.
2. **`app.py`** – A Streamlit application for model inference and reporting.

The system handles **imbalanced datasets**, performs **data preprocessing**, and provides evaluation metrics and visualizations.

---

## 2. `train_models.py` – Model Training Script

### 2.1 Imports

- **Data Handling:** `pandas`, `numpy`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Preprocessing & ML:** `scikit-learn`, `imbalanced-learn`
- **Neural Networks:** `tensorflow.keras`

### 2.2 Utility Functions

#### `print_model_metrics(y_true, y_pred, model_name)`

- Prints **classification report** and confusion matrix.
- Calculates **accuracy, precision, recall, F1-score**.
- Plots confusion matrix using `plot_confusion_matrix`.

#### `plot_confusion_matrix(cm, classes)`

- Visualizes confusion matrix with color-coded annotations.

#### `build_nn_model(input_dim)`

- Builds a **sequential neural network**:
  - Input layer: size = `input_dim`
  - Hidden layer: 32 neurons, ReLU activation
  - Output layer: 2 neurons, softmax activation
- Compiled with `Adam` optimizer and `sparse_categorical_crossentropy` loss.

#### `train_and_evaluate_classifier(clf, X_train, y_train, X_test, y_test, model_name)`

- Fits a **scikit-learn classifier**.
- Predicts on test data and prints metrics using `print_model_metrics`.
- Returns fitted model and predictions.

---

### 2.3 Main Workflow

#### 2.3.1 Data Loading & Exploration

```python
df = pd.read_csv('../data/creditcard.csv')
print(df.describe())
sns.countplot(x='Class', data=df)
```

- Checks class imbalance and transaction distributions (`Time` and `Amount`).

#### 2.3.2 Data Preprocessing

- **RobustScaler** used to scale `Time` and `Amount`.
- Columns reordered to place scaled features first.

#### 2.3.3 Train/Test Split

- StratifiedKFold ensures **class distribution is preserved**.
- Saves test sets for Streamlit app using `joblib`.

#### 2.3.4 Handling Class Imbalance

- **Random Under-Sampling:** Reduce majority class.
- **SMOTE Over-Sampling:** Generate synthetic minority samples.
- Visualizes new balanced dataset.

#### 2.3.5 Model Training

- Classifiers trained:

  - Logistic Regression
  - K-Nearest Neighbors (KNN)
  - Support Vector Machine (LinearSVC)
  - Decision Tree
  - Random Forest

- Neural networks trained on:

  - **Under-sampled dataset**
  - **SMOTE-over-sampled dataset**

- Hyperparameters tuned using `GridSearchCV`.

#### 2.3.6 Model Evaluation

- Metrics: **Accuracy, Precision, Recall, F1-score, ROC-AUC**
- Confusion matrices plotted for visualization.
- Performance comparison charts for selected models.

---

## 3. `app.py` – Streamlit App for Prediction

### 3.2 Key Sections

#### 3.2.1 Load Models

```python
models = {
    "Random Forest": joblib.load("../dump/rf_best.pkl"),
    "KNN": joblib.load("../dump/knn_best.pkl"),
    "NN - OverSample (SMOTE)": load_model("../dump/nn_oversample.h5")
}
```

- Loads pre-trained ML models and neural network models.

#### 3.2.2 File Upload -- Optional

```python
uploaded_file = st.file_uploader("Upload test dataset (CSV)")
```

- Users can upload custom CSV; otherwise, defaults are used.

#### 3.2.3 Model Selection

```python
model_choice = st.selectbox("Choose a model", list(models.keys()))
```

- Dropdown for selecting a model for prediction.

#### 3.2.4 Running Predictions

- Neural networks: handles multi-class probabilities and converts to binary predictions.
- Scikit-learn models: standard `predict()` method.

#### 3.2.5 Displaying Results

- **Classification report** in table format.
- **Heatmap** of precision, recall, and F1-score using Seaborn.

---

## 4. File Structure

```
project_root/
├─ data/                   # Original dataset
├─ dump/                   # Saved models and test sets
├─ src/
│  ├─ train_models.py      # Training & evaluation script
│  └─ app.py               # Streamlit deployment script
├─ Images/                # Visualizations & charts
└─ requirements.txt        # Dependencies
```

## 5. Deployment Instructions

1. Install dependencies:

````bash
pip install -r requirements.txt

2. Run the model
```bash
cd src
python train_model.py

3. Run visualisaitons
```bash
still inside the src directory || cd src
python graph.py
python results.py

4. Run the Streamlit app:
```bash
streamlit run src/app.py
````

5. Select model and click **Run Prediction**.
6. Review **classification report** and **heatmap**.

- **Optional Cloud Deployment:** Use **Streamlit Cloud** by linking your GitHub repository, selecting `app.py` as the main file, and deploying.

---

## 6. Notes

- Ensure **test dataset columns match** training data columns.
- Neural networks require TensorFlow/Keras compatibility.
- SMOTE is essential to handle **class imbalance** for minority fraud cases.
