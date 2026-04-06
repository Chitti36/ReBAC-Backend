import pandas as pd


def detect_anomalies(model, X, y):
    """
    Detect both false positives (granted when should deny)
    and false negatives (denied when should allow).
    Returns dict with two DataFrames and counts.
    """
    preds = model.predict(X)
    proba = model.predict_proba(X)

    false_positives = []
    false_negatives = []

    for i in range(len(y)):
        actual    = int(y.iloc[i])
        predicted = int(preds[i])
        confidence = round(float(max(proba[i])), 3)

        if actual == predicted:
            continue

        row = X.iloc[i].to_dict()
        row['Index']      = int(y.index[i])
        row['Actual']     = 'ALLOW' if actual == 1 else 'DENY'
        row['Predicted']  = 'ALLOW' if predicted == 1 else 'DENY'
        row['Confidence'] = confidence

        if actual == 0 and predicted == 1:
            false_positives.append(row)   # Should DENY but predicted ALLOW — security risk
        else:
            false_negatives.append(row)   # Should ALLOW but predicted DENY — access blocked

    return {
        "false_positives": pd.DataFrame(false_positives) if false_positives else pd.DataFrame(),
        "false_negatives": pd.DataFrame(false_negatives) if false_negatives else pd.DataFrame(),
        "fp_count": len(false_positives),
        "fn_count": len(false_negatives),
    }
