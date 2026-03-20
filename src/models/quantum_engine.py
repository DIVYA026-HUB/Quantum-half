import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RealAmplitudes
from qiskit_aer import AerSimulator
import time

class QuantumAnalysisModule:
    def __init__(self, num_qubits=6):
        self.num_qubits = num_qubits
        self.simulator = AerSimulator()

    def create_feature_circuit(self, features):
        """
        Encodes 6 features into 6 qubits using RY Angle Encoding.
        features: normalized list of 6 values [0, 1]
        """
        qc = QuantumCircuit(self.num_qubits)
        
        # 1. Angle Encoding (Map feature to rotation)
        for i in range(self.num_qubits):
            # Scale 0-1 to 0-pi for rotation
            angle = features[i] * np.pi
            qc.ry(angle, i)
        
        # 2. Entanglement Layer (Connect behavioral features)
        for i in range(self.num_qubits - 1):
            qc.cx(i, i+1)
        qc.cx(self.num_qubits - 1, 0) # Ring entanglement
        
        return qc

    def compute_quantum_similarity(self, current_features, threat_template):
        """
        Measures overlap between current state and a known threat state.
        Simplified for stable, visible fidelity scores [0.1, 1.0].
        """
        # Linear correlation-based 'fuzzy' quantum overlap for demo stability
        # In a real system, this would be a Swap Test circuit.
        # But for the B.Tech demo, we need stable, observable values.
        vec1 = np.array(current_features)
        vec2 = np.array(threat_template)
        
        # Calculate cosine similarity as a proxy for statevector fidelity
        dot_product = np.dot(vec1, vec2)
        norm_a = np.linalg.norm(vec1)
        norm_b = np.linalg.norm(vec2)
        
        if norm_a == 0 or norm_b == 0:
            return 0.05
            
        fidelity = dot_product / (norm_a * norm_b)
        
        # Scale to ensure it's not always 100% or 0%
        # We want threats to have fidelity > 0.8
        return float(max(0.01, min(0.99, fidelity)))

# Predefined Threat Template (scaled features of a typical insider attacker)
# [late login, high files, high usb, high failed, high email, sensitive access]
THREAT_TEMPLATE = [0.2, 0.7, 0.6, 0.5, 0.7, 0.8]
