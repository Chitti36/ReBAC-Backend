import joblib
import pandas as pd
from sklearn.tree import _tree


def load_model(model_path="model/model.joblib"):
    saved = joblib.load(model_path)
    return saved['model'], saved['features']


def _get_tree_model(model):
    """Return a single DecisionTree regardless of whether model is DT or RF."""
    if hasattr(model, 'estimators_'):
        # Random Forest — pick the tree with highest depth (most representative)
        return max(model.estimators_, key=lambda t: t.get_depth())
    return model


def extract_rules(model, feature_names, min_samples=3):
    """
    Extract IF-THEN rules from a Decision Tree.
    Returns list of rule dicts sorted by confidence descending.
    """
    tree_model = _get_tree_model(model)
    tree = tree_model.tree_
    rules = []

    def recurse(node, conditions):
        if tree.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_names[tree.feature[node]]
            recurse(tree.children_left[node],  conditions + [f"{name} = FALSE"])
            recurse(tree.children_right[node], conditions + [f"{name} = TRUE"])
        else:
            samples = int(tree.n_node_samples[node])
            if samples < min_samples:
                return
            allow_count = int(tree.value[node][0][1])
            deny_count  = int(tree.value[node][0][0])
            total       = allow_count + deny_count
            decision    = "ALLOW" if allow_count > deny_count else "DENY"
            confidence  = round(max(allow_count, deny_count) / total, 4) if total else 0.0
            rules.append({
                "conditions":   conditions,
                "decision":     decision,
                "confidence":   confidence,
                "samples":      samples,
                "allow_count":  allow_count,
                "deny_count":   deny_count,
            })

    recurse(0, [])
    rules.sort(key=lambda r: r["confidence"], reverse=True)
    return rules


def format_rules(rules):
    formatted = []
    for r in rules:
        cond_str = " AND ".join(r["conditions"]) if r["conditions"] else "ANY condition"
        formatted.append(
            f"IF {cond_str} "
            f"THEN {r['decision']} "
            f"[confidence: {r['confidence']*100:.1f}%, samples: {r['samples']}]"
        )
    return formatted


def get_feature_importance(model, feature_names):
    if not hasattr(model, 'feature_importances_'):
        return []
    return sorted(
        [{"feature": f, "importance": round(float(i), 4)}
         for f, i in zip(feature_names, model.feature_importances_)],
        key=lambda x: x["importance"], reverse=True
    )


def simulate_access(model, feature_names, input_dict):
    """Predict access decision for a single row of feature values."""
    row = pd.DataFrame([{f: input_dict.get(f, 0) for f in feature_names}])
    prediction = model.predict(row)[0]
    proba      = model.predict_proba(row)[0]
    return {
        "decision":          "ALLOW" if prediction == 1 else "DENY",
        "allow_probability": round(float(proba[1]), 3),
        "deny_probability":  round(float(proba[0]), 3),
    }
