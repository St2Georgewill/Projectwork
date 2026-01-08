import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, matthews_corrcoef, roc_curve, auc,
                             precision_recall_curve, mean_squared_error, mean_absolute_error, r2_score)

os.makedirs('figures', exist_ok=True)

def evaluate_classification(model, X_test, y_test, name='model'):
    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, 'predict_proba'):
        try:
            y_proba = model.predict_proba(X_test)[:,1]
        except Exception:
            y_proba = None

    cm = confusion_matrix(y_test, y_pred)
    metrics = {
        'model': name,
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y_test, y_pred))
    }
    if y_proba is not None:
        try:
            metrics['roc_auc'] = float(roc_auc_score(y_test, y_proba))
        except Exception:
            metrics['roc_auc'] = np.nan

    # save confusion matrix
    plt.figure()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion matrix: {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'figures/cm_{name}.png', dpi=150)
    plt.close()

    # ROC and PR
    if y_proba is not None:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc_val = auc(fpr, tpr)
        plt.figure()
        plt.plot(fpr, tpr, label=f'ROC (AUC={roc_auc_val:.3f})')
        plt.plot([0,1],[0,1],'--', color='grey')
        plt.xlabel('FPR')
        plt.ylabel('TPR')
        plt.title(f'ROC Curve: {name}')
        plt.legend(loc='lower right')
        plt.tight_layout()
        plt.savefig(f'figures/roc_{name}.png', dpi=150)
        plt.close()

        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        pr_auc = auc(recall, precision)
        plt.figure()
        plt.plot(recall, precision, label=f'PR (AUC={pr_auc:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve: {name}')
        plt.legend(loc='lower left')
        plt.tight_layout()
        plt.savefig(f'figures/pr_{name}.png', dpi=150)
        plt.close()

    return metrics

def evaluate_regression(model, X_test, y_test, name='model'):
    y_pred = model.predict(X_test)
    mse_val = mean_squared_error(y_test, y_pred)
    rmse_val = float(np.sqrt(mse_val))
    metrics = {
        'model': name,
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'mse': float(mse_val),
        'rmse': rmse_val,
        'r2': float(r2_score(y_test, y_pred))
    }

    # residuals
    resid = y_test - y_pred
    plt.figure()
    sns.scatterplot(x=y_pred, y=resid, alpha=0.4)
    plt.axhline(0, linestyle='--', color='red')
    plt.xlabel('Predicted')
    plt.ylabel('Residuals')
    plt.title(f'Residuals vs Predicted: {name}')
    plt.tight_layout()
    plt.savefig(f'figures/resid_{name}.png', dpi=150)
    plt.close()

    plt.figure()
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.4)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], '--', color='grey')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Predicted vs Actual: {name}')
    plt.tight_layout()
    plt.savefig(f'figures/pred_vs_actual_{name}.png', dpi=150)
    plt.close()

    return metrics
