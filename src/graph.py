from graphviz import Digraph

# Create a directed graph
dot = Digraph(comment='Cloud-Based Fraud Detection Framework', format='png')

# Set global node style
dot.attr('node', shape='rectangle', style='filled', fontname='Helvetica', fontsize='10')

# Layers with colors
dot.node('A', 'Data Source / Data Collection Layer', fillcolor='#AED6F1')  # Light Blue
dot.node('B', 'Data Preprocessing Layer', fillcolor='#A9DFBF')  # Light Green
dot.node('C', 'Feature Engineering Module', fillcolor='#F9E79F')  # Light Yellow
dot.node('D', 'Model Training', fillcolor='#F5B7B1')  # Light Red
dot.node('E', 'Model Evaluation', fillcolor='#D2B4DE')  # Light Purple
dot.node('F', 'Fraud Prediction / Inference Engine', fillcolor='#FAD7A0')  # Light Orange
dot.node('G', 'Alert and Reporting System', fillcolor='#85C1E9')  # Light Blue

# Data Preprocessing Steps
dot.node('B1', 'Data Cleaning\n(Removing duplicates & inconsistencies)', fillcolor='#ABEBC6')
dot.node('B2', 'Normalization\n(Scaling features)', fillcolor='#ABEBC6')
dot.node('B3', 'Handling Imbalance\n(SMOTE)', fillcolor='#ABEBC6')

# Feature Engineering Steps
dot.node('C1', 'Feature Selection\n(Select relevant features)', fillcolor='#FCF3CF')
dot.node('C2', 'Dimensionality Reduction\n(PCA or scaling)', fillcolor='#FCF3CF')

# Model Training Steps
dot.node('D1', 'Logistic Regression (LR)', fillcolor='#F5CBA7')
dot.node('D2', 'Random Forest (RF)', fillcolor='#F5CBA7')
dot.node('D2', 'Decision Tree (DT)', fillcolor='#F5CBA7')
dot.node('D3', 'Neural Networks (with oversampling)', fillcolor='#F5CBA7')
dot.node('D4', 'K-Nearest Neighbors (KNN)', fillcolor='#F5CBA7')
dot.node('D5', 'SVM', fillcolor='#F5CBA7')

# Model Evaluation Steps
dot.node('E1', 'Metrics: Accuracy, Precision, Recall, F1-score, AUC-ROC', fillcolor='#D7BDE2')
dot.node('E2', 'Cross-validation: 10-fold', fillcolor='#D7BDE2')

# Edges
dot.edge('A', 'B')
dot.edge('B', 'B1')
dot.edge('B', 'B2')
dot.edge('B', 'B3')
dot.edge('B', 'C')
dot.edge('C', 'C1')
dot.edge('C', 'C2')
dot.edge('C', 'D')
dot.edge('D', 'D1')
dot.edge('D', 'D2')
dot.edge('D', 'D3')
dot.edge('D', 'D4')
dot.edge('D', 'D5')
dot.edge('D', 'E')
dot.edge('E', 'E1')
dot.edge('E', 'E2')
dot.edge('E', 'F')
dot.edge('F', 'G')

# Render the graph to a PNG file and open it
dot.render('cloud_fraud_framework', view=True)
