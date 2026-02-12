import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt

# ---------------- LOAD DATA ----------------
data = pd.read_csv('../dataset/student_data.csv')

# ---------------- ENCODING ----------------
le_interest = LabelEncoder()
le_performance = LabelEncoder()

data['interest'] = le_interest.fit_transform(data['interest'])
data['performance'] = le_performance.fit_transform(data['performance'])

# ---------------- FEATURES & TARGET ----------------
X = data[['math_marks', 'core_marks', 'comm_marks', 'attendance', 'interest']]
y = data['performance']

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# ---------------- MODEL TRAINING ----------------
model = LogisticRegression(
    max_iter=2000,
    solver='lbfgs',
    n_jobs=-1
)

model.fit(X_train, y_train)

# ---------------- PREDICTION ----------------
y_pred = model.predict(X_test)

# ---------------- ACCURACY ----------------
accuracy = accuracy_score(y_test, y_pred)
print("Model Accuracy:", round(accuracy, 4))

# ---------------- CLASSIFICATION REPORT ----------------
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=le_performance.classes_))

# ---------------- AI CAREER RECOMMENDATION MODULE ----------------
def recommend_career(performance_label, interest_label):
    if performance_label == 'good' and interest_label == 'technical':
        return 'Software Engineer / Core Engineering'
    elif performance_label == 'good' and interest_label == 'non-technical':
        return 'Management / MBA'
    elif performance_label == 'average' and interest_label == 'technical':
        return 'IT Support / Skill-based Technical Roles'
    elif performance_label == 'average' and interest_label == 'non-technical':
        return 'Business Analyst / Sales'
    else:
        return 'Skill Improvement & Re-training Recommended'


# ---------------- SAMPLE STUDENT DEMO ----------------
sample_student = pd.DataFrame(
    [[75, 78, 72, 85, le_interest.transform(['technical'])[0]]],
    columns=['math_marks', 'core_marks', 'comm_marks', 'attendance', 'interest']
)

predicted = model.predict(sample_student)
predicted_label = le_performance.inverse_transform(predicted)[0]

career = recommend_career(predicted_label, 'technical')

print("\nPredicted Performance:", predicted_label)
print("Recommended Career Path:", career)

# ---------------- CONFUSION MATRIX ----------------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()

classes = le_performance.classes_
plt.xticks(np.arange(len(classes)), classes)
plt.yticks(np.arange(len(classes)), classes)

for i in range(len(classes)):
    for j in range(len(classes)):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.tight_layout()
plt.show()
