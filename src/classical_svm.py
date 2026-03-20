from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import load_and_preprocess_data

def train_classical_svm(X_train, y_train):
    """
    Trains a classical RBF kernel SVM.
    """
    print("Training Classical SVM...")
    svm = SVC(kernel='rbf', probability=True)
    svm.fit(X_train, y_train)
    return svm

def evaluate_model(model, X_test, y_test, model_name="Classical SVM"):
    """
    Evaluates the model on test data.
    """
    print(f"Evaluating {model_name}...")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {acc:.4f}")
    print("Classification Report:")
    print(report)
    print("Confusion Matrix:")
    print(cm)
    
    return acc, report, cm

if __name__ == "__main__":
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(samples=1000)
    
    svm_model = train_classical_svm(X_train, y_train)
    evaluate_model(svm_model, X_test, y_test)
    
    # Save model (optional)
    # import joblib
    # joblib.dump(svm_model, 'models/classical_svm.pkl')
