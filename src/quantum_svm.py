import numpy as np
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_aer import AerSimulator
from sklearn.svm import SVC
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import load_and_preprocess_data
from src.classical_svm import evaluate_model
import time

def train_quantum_svm(X_train, y_train):
    """
    Trains a Quantum Support Vector Machine (QSVM).
    - Uses ZZFeatureMap for quantum encoding.
    - Uses FidelityQuantumKernel to compute the kernel matrix.
    """
    print("Initializing Quantum Feature Map...")
    num_features = X_train.shape[1]
    feature_map = ZZFeatureMap(feature_dimension=num_features, reps=2, entanglement='linear')
    
    print("Computing Quantum Kernel Matrix (this may take a few minutes)...")
    start_time = time.time()
    
    q_kernel = FidelityQuantumKernel(feature_map=feature_map)
    
    # Precompute the training kernel matrix
    matrix_train = q_kernel.evaluate(x_vec=X_train)
    
    print(f"Kernel computation completed in {time.time() - start_time:.2f} seconds.")
    
    print("Training SVC with Quantum Kernel...")
    qsvm = SVC(kernel='precomputed', probability=True)
    qsvm.fit(matrix_train, y_train)
    
    return qsvm, q_kernel

def evaluate_qsvm(qsvm, q_kernel, X_train, X_test, y_test):
    """
    Evaluates the QSVM on test data.
    The test kernel matrix must be computed using (X_test, X_train).
    """
    print("Computing Test Kernel Matrix...")
    matrix_test = q_kernel.evaluate(x_vec=X_test, y_vec=X_train)
    
    return evaluate_model(qsvm, matrix_test, y_test, model_name="Quantum SVM")

if __name__ == "__main__":
    # For QSVM, we use a smaller subset to keep simulation time reasonable
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data(samples=100)
    
    qsvm_model, q_kernel = train_quantum_svm(X_train, y_train)
    evaluate_qsvm(qsvm_model, q_kernel, X_train, X_test, y_test)
