import pennylane as qml
import numpy as np
import pandas as pd
import os
import joblib

# Number of qubits
N_QUBITS = 4

# Number of variational layers
N_LAYERS = 2

# Quantum simulator
dev = qml.device("default.qubit", wires=N_QUBITS)


@qml.qnode(dev)
def quantum_circuit(x, weights):
    """
    4-qubit Variational Quantum Circuit.

    Input features:
    0 -> Stress Level
    1 -> Sleep Duration
    2 -> Heart Rate
    3 -> Age
    """

    # Feature encoding
    for i in range(N_QUBITS):
        qml.RY(x[i], wires=i)

    # Variational layers
    for layer in range(N_LAYERS):

        for i in range(N_QUBITS):
            qml.RY(
                weights[layer, i, 0],
                wires=i
            )
            qml.RZ(
                weights[layer, i, 1],
                wires=i
            )

        # Entanglement
        for i in range(N_QUBITS - 1):
            qml.CNOT(
                wires=[i, i + 1]
            )

    # Measurements
    return [
        qml.expval(qml.PauliZ(i))
        for i in range(N_QUBITS)
    ]


def quantum_features(X, weights):
    """
    Transform input samples into quantum feature vectors.
    """
    return np.array([
        quantum_circuit(x, weights)
        for x in X
    ])


def initialize_weights(seed=42):
    """
    Initialize VQC parameters.
    """
    np.random.seed(seed)

    return np.random.randn(
        N_LAYERS,
        N_QUBITS,
        2
    )


if __name__ == "__main__":

    # Demonstration
    weights = initialize_weights()

    sample = np.array([
        0.5,
        0.7,
        0.3,
        0.4
    ])

    output = quantum_circuit(
        sample,
        weights
    )

    print("Quantum circuit output:")
    print(output)

    print("\nCircuit:")
    print(qml.draw(quantum_circuit)(sample, weights))

# ---------------------------------------------------------
# Q-SLEEP PREDICTION FUNCTION
# ---------------------------------------------------------

def predict_sleep_risk(payload):
    """
    Predict sleep risk using the trained quantum-hybrid pipeline.

    Required payload:
        Stress Level
        Sleep Duration
        Heart Rate
        Age
    """

    # 1. Extract the SAME 4 features used by the VQC
        # 1. Extract the SAME 4 features used by the VQC
    X = pd.DataFrame([{
        "Stress Level": float(payload["Stress Level"]),
        "Sleep Duration": float(payload["Sleep Duration"]),
        "Heart Rate": float(payload["Heart Rate"]),
        "Age": float(payload["Age"])
    }])
    
    # 2. Load quantum scaler
    scaler = joblib.load(
        os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "models",
            "quantum_scaler.pkl"
        )
    )

    # 3. Scale features
    X_scaled = scaler.transform(X)

    # 4. Load trained VQC weights
    weights = np.load(
        os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "models",
            "vqc_weights.npy"
        )
    )

    # 5. Generate quantum features
    X_quantum = quantum_features(
        X_scaled,
        weights
    )

    # 6. Load trained quantum/classical classifier
    classifier = joblib.load(
        os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "models",
            "quantum_classifier.pkl"
        )
    )

    # 7. Predict
    prediction = classifier.predict(X_quantum)[0]

    # 8. Decode label if encoder exists
    encoder_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "models",
        "quantum_label_encoder.pkl"
    )

    if os.path.exists(encoder_path):
        encoder = joblib.load(encoder_path)

        try:
            prediction = encoder.inverse_transform(
                [prediction]
            )[0]
        except Exception:
            pass

    return prediction