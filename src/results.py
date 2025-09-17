import matplotlib.pyplot as plt
import numpy as np

# Model names
models = [
    "Logistic Regression",
    "KNN",
    "SVM",
    "Decision Tree",
    "Random Forest",
    "NN Undersampled",
    "NN Oversampled"
]

# Metrics
precision = [0.0573, 0.5316, 0.0655, 0.0279, 0.2530, 0.0614, 0.6814]
recall    = [0.8673, 0.8571, 0.8673, 0.8980, 0.8571, 0.9184, 0.7857]
f1_score  = [0.1075, 0.6562, 0.1219, 0.0541, 0.3907, 0.1152, 0.7299]

x = np.arange(len(models))
width = 0.25

# Bar chart
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(x - width, precision, width, label='Precision')
ax.bar(x, recall, width, label='Recall')
ax.bar(x + width, f1_score, width, label='F1-score')

ax.set_ylabel('Scores')
ax.set_title('Performance Comparison of Models')
ax.set_xticks(x)
ax.set_xticklabels(models, rotation=25, ha="right")
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()

# Determine top 3 models based on F1-score
top3_idx = np.argsort(f1_score)[-3:][::-1]
print("Top 3 Models based on F1-score:")
for idx in top3_idx:
    print(f"{models[idx]}: F1-score = {f1_score[idx]:.4f}")
