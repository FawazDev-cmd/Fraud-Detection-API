from app.ml.model_contract import predict_fraud_probability

def predict_transaction(model, features, threshold):
    probability = predict_fraud_probability(model, features)
    return {
        "fraud_probability": probability,
        "is_fraud": probability >= threshold,
        "threshold": threshold,
    }
