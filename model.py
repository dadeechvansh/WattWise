"""Step 4: train the detector, choose the alert threshold, and measure how good it is."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score, f1_score)
from features import FEATURES


def train_model(train, columns=FEATURES):
    """Gradient boosting: many small decision trees, each one fixing the mistakes of the last.
    class_weight='balanced' because anomalies are rare."""
    model = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                           l2_regularization=1.0, class_weight="balanced",
                                           early_stopping=False, random_state=42)
    return model.fit(train[columns], train["anomaly"])


def pick_threshold(y, score):
    """The score cut-off with the best F1 on the validation period."""
    precision, recall, cutoffs = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(cutoffs[int(np.nanargmax(f1))])


def evaluate(y, flagged, score=None):
    """Precision, recall, F1 and friends for one set of predictions."""
    tn, fp, fn, tp = confusion_matrix(y, flagged, labels=[0, 1]).ravel()
    return {
        "precision": float(precision_score(y, flagged, zero_division=0)),
        "recall": float(recall_score(y, flagged, zero_division=0)),
        "f1": float(f1_score(y, flagged, zero_division=0)),
        "avg_precision": float(average_precision_score(y, score)) if score is not None and y.sum() else None,
        "accuracy": float((tp + tn) / len(y)),
        "flagged": int(flagged.sum()), "actual": int(y.sum()),
        "true_pos": int(tp), "false_pos": int(fp), "false_neg": int(fn),
    }


def old_version(train, test):
    """WattWise 1.0 for comparison: Isolation Forest, 5 simple features, fixed 5% contamination."""
    median = train.groupby("building_id")["meter_reading"].median()

    def five_features(d):
        return np.column_stack([
            np.log1p(d["meter_reading"]), d["timestamp"].dt.hour, d["timestamp"].dt.dayofweek,
            d["timestamp"].dt.month, d["meter_reading"] - d["building_id"].map(median)])

    forest = IsolationForest(n_estimators=200, contamination=0.05, random_state=42).fit(five_features(train))
    x = five_features(test)
    flagged = (forest.predict(x) == -1).astype(int)
    return evaluate(test["anomaly"].to_numpy(), flagged, -forest.score_samples(x))
