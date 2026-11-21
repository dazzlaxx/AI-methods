from sklearn.metrics import f1_score, accuracy_score, classification_report

def evaluate(y_true, y_pred, name):
    labels = sorted(set(y_true))          # класс «не определено» не добавляет нулевой F1 в среднее
    return {'approach': name,
            'macro_f1': round(f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0), 4),
            'accuracy': round(accuracy_score(y_true, y_pred), 4)}

def report(y_true, y_pred):
    labels = sorted(set(y_true))
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
