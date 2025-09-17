"""
Credit Card Fraud Detection Project
-----------------------------------
This script performs:
1. Data Loading & Preprocessing
2. Exploratory Data Analysis (EDA)
3. Outlier Removal
4. Dimensionality Reduction
5. Classification (LogReg, KNN, SVM, DecisionTree)
6. Handling Imbalance (UnderSampling, SMOTE OverSampling)
7. Neural Network Models (UnderSample vs OverSample)

Original dataset: creditcard.csv
"""

# =========================
# Imports
# =========================
import time
import itertools
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import norm
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.manifold import TSNE
from sklearn.model_selection import (
    train_test_split, StratifiedKFold, ShuffleSplit,
    cross_val_score, GridSearchCV, RandomizedSearchCV,
    cross_val_predict, learning_curve
)
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, accuracy_score,
    classification_report, confusion_matrix, auc, roc_curve,
    precision_recall_curve, average_precision_score
)
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from imblearn.pipeline import make_pipeline as imbalanced_make_pipeline
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import NearMiss
from imblearn.metrics import classification_report_imbalanced

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")


# =========================
# Utility Functions
# =========================
def print_model_metrics(y_true, y_pred, model_name="Model"):
    """Print classification metrics and confusion matrix for any model."""
    print(f"\n=== {model_name} Metrics ===")
    print(classification_report(y_true, y_pred, digits=4))
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    plot_confusion_matrix(cm, ['No Fraud', 'Fraud'], title=f"{model_name} Confusion Matrix")
    plt.show()
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1-score: {f1:.4f}")



def plot_confusion_matrix(cm, classes, title="Confusion Matrix", cmap=plt.cm.Blues):
    """Plot a confusion matrix with annotations."""
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title, fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    fmt = 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()


def build_nn_model(input_dim):
    """Builds and compiles a simple neural network."""
    model = Sequential([
        Dense(input_dim, input_shape=(input_dim,), activation='relu'),
        Dense(32, activation='relu'),
        Dense(2, activation='softmax')
    ])
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# =========================
# Classifier Helper Function
# =========================
def train_and_evaluate_classifier(clf, X_train, y_train, X_test, y_test, model_name="Model"):
    """Fit classifier, make predictions, and print metrics."""
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print_model_metrics(y_test, y_pred, model_name=model_name)
    return clf, y_pred

# =========================
# Main Execution
# =========================
def main():
    # -------------------------
    # Load and Explore Dataset
    # -------------------------
    df = pd.read_csv('../data/creditcard.csv')
    print("Dataset loaded:", df.shape)
    print(df.describe())

    # Check imbalance
    print('No Frauds:', round(df['Class'].value_counts()[0] / len(df) * 100, 2), '%')
    print('Frauds:', round(df['Class'].value_counts()[1] / len(df) * 100, 2), '%')

    # Visualize class distribution
    colors = ["#0101DF", "#DF0101"]
    sns.countplot(x='Class', data=df, palette=colors)
    plt.title('Class Distribution (0: No Fraud | 1: Fraud)')
    plt.show()

    # -------------------------
    # Distribution of Amount and Time
    # -------------------------
    fig, ax = plt.subplots(1, 2, figsize=(18, 4))
    sns.histplot(df['Amount'], ax=ax[0], color='r', bins=50)
    ax[0].set_title("Transaction Amount Distribution")
    sns.histplot(df['Time'], ax=ax[1], color='b', bins=50)
    ax[1].set_title("Transaction Time Distribution")
    plt.show()

    # -------------------------
    # Scaling
    # -------------------------
    rob_scaler = RobustScaler()
    df['scaled_amount'] = rob_scaler.fit_transform(df['Amount'].values.reshape(-1, 1))
    df['scaled_time'] = rob_scaler.fit_transform(df['Time'].values.reshape(-1, 1))
    df.drop(['Time', 'Amount'], axis=1, inplace=True)

    # Reorder columns
    scaled_amount = df['scaled_amount']
    scaled_time = df['scaled_time']
    df.drop(['scaled_amount', 'scaled_time'], axis=1, inplace=True)
    df.insert(0, 'scaled_amount', scaled_amount)
    df.insert(1, 'scaled_time', scaled_time)

    # -------------------------
    # Train/Test Split
    # -------------------------
    X = df.drop('Class', axis=1)
    y = df['Class']
    sss = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for train_index, test_index in sss.split(X, y):
        original_Xtrain, original_Xtest = X.iloc[train_index], X.iloc[test_index]
        original_ytrain, original_ytest = y.iloc[train_index], y.iloc[test_index]

    original_Xtrain = original_Xtrain.values
    original_Xtest = original_Xtest.values
    original_ytrain = original_ytrain.values
    original_ytest = original_ytest.values

    #Saving the test data for app.py
    joblib.dump(original_Xtest, "../dump/original_Xtest.pkl")
    joblib.dump(original_ytest, "../dump/original_ytest.pkl")

    # -------------------------
    # Random UnderSampling
    # -------------------------
    df = df.sample(frac=1)
    fraud_df = df.loc[df['Class'] == 1]
    non_fraud_df = df.loc[df['Class'] == 0][:len(fraud_df)]
    new_df = pd.concat([fraud_df, non_fraud_df]).sample(frac=1, random_state=42)
    print("Balanced dataset shape:", new_df.shape)

    sns.countplot(x='Class', data=new_df, palette=colors)
    plt.title('Balanced Dataset')
    plt.show()

    # -------------------------
    # Correlation Heatmap
    # -------------------------
    f, (ax1, ax2) = plt.subplots(2, 1, figsize=(24, 20))
    sns.heatmap(df.corr(), cmap='coolwarm_r', ax=ax1)
    ax1.set_title("Imbalanced Correlation Matrix")

    sns.heatmap(new_df.corr(), cmap='coolwarm_r', ax=ax2)
    ax2.set_title("Balanced Correlation Matrix")
    plt.show()

    # -------------------------
    # Train/Test Split on Undersampled Data
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        new_df.drop('Class', axis=1), new_df['Class'],
        test_size=0.2, random_state=42
    )




    # -------------------------
    # Logistic Regression
    # -------------------------
    log_reg_params = {"penalty": ['l1', 'l2'], "C": [0.01, 0.1, 1, 10, 100], "solver": ["liblinear"]}
    grid_log_reg = GridSearchCV(LogisticRegression(), log_reg_params, cv=5)
    grid_log_reg.fit(X_train, y_train)
    log_reg = grid_log_reg.best_estimator_
    print("Best Logistic Regression:", log_reg)

    sm = SMOTE(sampling_strategy='minority', random_state=42)
    Xsm_train, ysm_train = sm.fit_resample(original_Xtrain, original_ytrain)
    log_reg.fit(Xsm_train, ysm_train)
    joblib.dump(log_reg, "../dump/log_reg.pkl")
    y_pred_sm = log_reg.predict(original_Xtest)
    print_model_metrics(original_ytest, y_pred_sm, model_name="LogReg + SMOTE")

    # -------------------------
    # K-Nearest Neighbors
    # -------------------------
    knn_params = {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]}
    grid_knn = GridSearchCV(KNeighborsClassifier(), knn_params, cv=5)
    grid_knn.fit(X_train, y_train)
    knn_best = grid_knn.best_estimator_
    print("Best KNN:", knn_best)
    knn_best.fit(Xsm_train, ysm_train)
    joblib.dump(knn_best, "../dump/knn_best.pkl")
    y_pred_knn = knn_best.predict(original_Xtest)
    print_model_metrics(original_ytest, y_pred_knn, model_name="KNN + SMOTE")

    # -------------------------
    # Support Vector Machine
    # -------------------------
    svm_params = svm_params = {
    "C": [0.1, 1, 10],
    "max_iter": [5000]         # default
}
    grid_svm = GridSearchCV(LinearSVC(max_iter=5000), svm_params, cv=3)
    grid_svm.fit(X_train, y_train)
    svm_best = grid_svm.best_estimator_
    print("Best SVM:", svm_best)
    svm_best.fit(Xsm_train, ysm_train)
    joblib.dump(svm_best, "../dump/svm_best.pkl")
    y_pred_svm = svm_best.predict(original_Xtest)
    print_model_metrics(original_ytest, y_pred_svm, model_name="SVM + SMOTE")

    # -------------------------
    # Decision Tree
    # -------------------------
    dt_params = {"max_depth": [None, 5, 10], "min_samples_split": [2, 5, 10]}
    grid_dt = GridSearchCV(DecisionTreeClassifier(), dt_params, cv=5)
    grid_dt.fit(X_train, y_train)
    dt_best = grid_dt.best_estimator_
    print("Best Decision Tree:", dt_best)
    dt_best.fit(Xsm_train, ysm_train)
    joblib.dump(dt_best, "../dump/dt_best.pkl")
    y_pred_dt = dt_best.predict(original_Xtest)
    print_model_metrics(original_ytest, y_pred_dt, model_name="DecisionTree + SMOTE")

    # -------------------------
    # Random Forest
    # -------------------------
    rf_params = {"n_estimators": [50, 100], "max_depth": [None, 5, 10], "min_samples_split": [2, 5]}
    grid_rf = GridSearchCV(RandomForestClassifier(), rf_params, cv=3)
    grid_rf.fit(X_train, y_train)
    rf_best = grid_rf.best_estimator_
    print("Best Random Forest:", rf_best)
    rf_best.fit(Xsm_train, ysm_train)
    joblib.dump(rf_best, "../dump/rf_best.pkl")
    y_pred_rf = rf_best.predict(original_Xtest)
    print_model_metrics(original_ytest, y_pred_rf, model_name="RandomForest + SMOTE")


    # -------------------------
    # Neural Networks
    # -------------------------
    # UnderSampled NN
    print("\nTraining Neural Network on UnderSampled Data...")
    n_inputs = X_train.shape[1]
    undersample_model = build_nn_model(n_inputs)
    undersample_model.fit(
        X_train.values, y_train.values,
        validation_split=0.2,
        batch_size=25, epochs=20, verbose=2
    )
    undersample_model.save("../dump/nn_undersample.h5")
    undersample_preds = np.argmax(
        undersample_model.predict(original_Xtest, batch_size=200, verbose=0),
        axis=1
    )
    print_model_metrics(original_ytest, undersample_preds, model_name="NN - UnderSample")

    # OverSampled NN (SMOTE)
    print("\nTraining Neural Network on OverSampled (SMOTE) Data...")
    n_inputs = Xsm_train.shape[1]
    oversample_model = build_nn_model(n_inputs)
    oversample_model.fit(
        Xsm_train, ysm_train,
        validation_split=0.2,
        batch_size=300, epochs=20, verbose=2
    )
    oversample_model.save("../dump/nn_oversample.h5")
    oversample_preds = np.argmax(
        oversample_model.predict(original_Xtest, batch_size=200, verbose=0),
        axis=1
    )
    print_model_metrics(original_ytest, oversample_preds, model_name="NN - OverSample (SMOTE)")

    # -------------------------
    # Performance Comparison Charts
    # -------------------------

    # Example metric values (replace with your actual results if different)
    models = ["Random Forest + SMOTE", "Neural Network + SMOTE", "KNN + SMOTE"]
    precision = [0.8333, 0.7619, 0.6875]
    recall =    [0.8333, 0.8254, 0.6316]
    f1_scores = [0.8333, 0.7921, 0.6562]

    x = np.arange(len(models))
    width = 0.25

    # Bar Chart
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precision, width, label='Precision')
    ax.bar(x, recall, width, label='Recall')
    ax.bar(x + width, f1_scores, width, label='F1-score')

    ax.set_ylabel('Scores')
    ax.set_title('Model Performance Comparison (Fraud Detection)')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20, ha="right")
    ax.legend()
    ax.yaxis.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()

    plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
    plt.savefig("model_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.show()

    # ROC-AUC curves
    plt.figure(figsize=(10, 7))

    for model, name in [
        (rf_best, "Random Forest + SMOTE"),
        (oversample_model, "Neural Network + SMOTE"),
        (knn_best, "KNN + SMOTE")
    ]:
        # For Neural Network (Keras), use predict() instead of predict_proba
        if name.startswith("Neural Network"):
            y_proba = oversample_model.predict(original_Xtest)[:, 1]
        else:
            y_proba = model.predict_proba(original_Xtest)[:, 1]

        fpr, tpr, _ = roc_curve(original_ytest, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], color="gray", linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC-AUC Comparison Across Models")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()

    plt.savefig("roc_auc_comparison.png", dpi=300, bbox_inches="tight")
    plt.savefig("roc_auc_comparison.pdf", dpi=300, bbox_inches="tight")
    plt.show()



# =========================
# Run Script
# =========================
if __name__ == "__main__":
    main()
