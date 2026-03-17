import pickle
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from preprocess import load_data, preprocess_data



df = load_data("dataset/heart.csv")


X, y, scaler = preprocess_data(df)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


lr = LogisticRegression(max_iter=1000)  # increased iterations to avoid convergence issues
rf = RandomForestClassifier(random_state=42)


lr.fit(X_train, y_train)
rf.fit(X_train, y_train)


lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)



def evaluate(y_true, pred, name):
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_true, pred))
    print("Precision:", precision_score(y_true, pred))
    print("Recall:", recall_score(y_true, pred))
    print("F1:", f1_score(y_true, pred))



evaluate(y_test, lr_pred, "Logistic Regression")
evaluate(y_test, rf_pred, "Random Forest")



if accuracy_score(y_test, rf_pred) > accuracy_score(y_test, lr_pred):
    best_model = rf
    print("\nSelected Model: Random Forest")
else:
    best_model = lr
    print("\nSelected Model: Logistic Regression")



pickle.dump(best_model, open("model/model.pkl", "wb"))
pickle.dump(scaler, open("model/scaler.pkl", "wb"))