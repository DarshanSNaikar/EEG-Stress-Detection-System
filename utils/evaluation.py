from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def print_evaluation(y_true, y_pred, y_prob=None):
    """Print evaluation metrics for a classification model."""
    print("\nEvaluation Results")
    print("-------------------")
    print(f"Accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=3))
    if y_prob is not None:
        print(f"Average probability for predicted class: {y_prob.max(axis=1).mean():.3f}")
