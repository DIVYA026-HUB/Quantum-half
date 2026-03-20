import sys
import os

# Add the project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from src.data_preprocessing import load_and_preprocess_data
from src.classical_svm import train_classical_svm, evaluate_model
from src.quantum_svm import train_quantum_svm, evaluate_qsvm

def run_comparison(samples=100):
    print(f"--- Starting Comparative Analysis with {samples} samples ---")
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(samples=samples)
    
    # Classical SVM
    c_svm = train_classical_svm(X_train, y_train)
    c_acc, c_report, c_cm = evaluate_model(c_svm, X_test, y_test, model_name="Classical SVM")
    
    # Quantum SVM
    q_svm, q_kernel = train_quantum_svm(X_train, y_train)
    q_acc, q_report, q_cm = evaluate_qsvm(q_svm, q_kernel, X_train, X_test, y_test)
    
    # Summary Table
    results = pd.DataFrame({
        'Metric': ['Accuracy'],
        'Classical SVM': [c_acc],
        'Quantum SVM': [q_acc]
    })
    
    print("\n--- Final Results Comparison ---")
    print(results)
    
    # Plotting
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sns.heatmap(c_cm, annot=True, fmt='d', ax=ax[0], cmap='Blues')
    ax[0].set_title("Classical SVM Confusion Matrix")
    
    sns.heatmap(q_cm, annot=True, fmt='d', ax=ax[1], cmap='Greens')
    ax[1].set_title("Quantum SVM Confusion Matrix")
    
    plt.tight_layout()
    plt.savefig('comparison_results.png')
    print("\nComparison plots saved to 'comparison_results.png'")
    
    return results

if __name__ == "__main__":
    run_comparison(100)
