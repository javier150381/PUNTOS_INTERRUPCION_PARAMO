# =============================================================================
# BENCHMARKING: LSTM-AUTOENCODER VS ISOLATION FOREST
# Comparison of Anomaly Detection Models for Paramo Disturbances
# =============================================================================
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, ConfusionMatrixDisplay
)

# Import configurations and preprocessing from the main script
from lstm_autoencoder_paramo import (
    Cfg, cargar_datos, agregar_features_extra, normalizar, 
    preparar_secuencias, construir_modelo, calcular_errores, umbral_optimo_f1
)

# Set seeds for reproducibility
np.random.seed(42)

def main():
    print("\n" + "="*60)
    print("  BENCHMARKING: LSTM-AE VS ISOLATION FOREST")
    print("="*60)

    # 1. Load and Prepare Data (Using same logic as LSTM-AE)
    df_sano, df_perdida = cargar_datos()
    df_sano = agregar_features_extra(df_sano)
    df_perdida = agregar_features_extra(df_perdida)
    
    ds_norm, dp_norm, _ = normalizar(df_sano, df_perdida)
    X_train, X_eval, y_eval, _, _ = preparar_secuencias(ds_norm, dp_norm)

    # 2. Reshape patterns for Isolation Forest (Flatten sequences)
    # Sequential (N, Window, Features) -> (N, Window * Features)
    n_train, win, feat = X_train.shape
    X_train_flat = X_train.reshape(n_train, win * feat)
    X_eval_flat = X_eval.reshape(X_eval.shape[0], win * feat)
    
    print(f"\n[INFO] Data flattened for IForest: {X_eval_flat.shape}")

    # 3. Model 1: LSTM-Autoencoder (Loading Weights)
    print("\n" + "-"*40)
    print("  MODEL 1: LSTM-Autoencoder")
    print("-"*40)
    
    lstm_model = construir_modelo(Cfg.WINDOW, len(Cfg.FEATURES))
    ckpt_path = os.path.join(Cfg.OUT_DIR, 'best_model.keras')
    
    if os.path.exists(ckpt_path):
        lstm_model.load_weights(ckpt_path)
        print(f"  [OK] LSTM weights loaded from {ckpt_path}")
    else:
        print("  [ERROR] LSTM model not found. Please run the main script first.")
        return

    # LSTM Predictions (MSE as anomaly score)
    lstm_scores = calcular_errores(lstm_model, X_eval)
    # Get optimal threshold for metrics calculation
    lstm_thr, _ = umbral_optimo_f1(lstm_scores, y_eval)
    lstm_preds = (lstm_scores > lstm_thr).astype(int)

    # 4. Model 2: Isolation Forest (Baseline)
    print("\n" + "-"*40)
    print("  MODEL 2: Isolation Forest")
    print("-"*40)
    
    # Train on healthy data only
    iforest = IsolationForest(
        n_estimators=200, 
        max_samples='auto', 
        contamination=0.1,  # Initial assumption
        random_state=42, 
        n_jobs=-1
    )
    
    print("  [INFO] Training Isolation Forest...")
    iforest.fit(X_train_flat)
    
    # IForest scores (decision_function returns mean anomaly score; lower is more anomalous)
    # We negate it so higher is more anomalous for consistent AUC comparison
    if_scores = -iforest.decision_function(X_eval_flat)
    
    # Find optimal threshold for IForest as well to be fair
    if_thr, _ = umbral_optimo_f1(if_scores, y_eval)
    if_preds = (if_scores > if_thr).astype(int)

    # 5. Metrics Comparison
    metrics = []
    for name, y_scores, y_preds in [("LSTM-Autoencoder", lstm_scores, lstm_preds), 
                                     ("Isolation Forest", if_scores, if_preds)]:
        auc = roc_auc_score(y_eval, y_scores)
        f1 = f1_score(y_eval, y_preds)
        prec = precision_score(y_eval, y_preds)
        rec = recall_score(y_eval, y_preds)
        
        metrics.append({
            "Model": name,
            "AUC-ROC": auc,
            "F1-Score": f1,
            "Precision": prec,
            "Recall": rec
        })
        
        print(f"\n{name} Results:")
        print(classification_report(y_eval, y_preds, target_names=['Healthy', 'Disturbed']))

    df_metrics = pd.DataFrame(metrics)
    print("\nMetric Comparison Table:")
    print(df_metrics.to_string(index=False))

    # 6. Comparative Visualization (ROC Curve)
    plt.figure(figsize=(10, 8))
    
    # Plot LSTM-AE ROC
    fpr_l, tpr_l, _ = roc_curve(y_eval, lstm_scores)
    plt.plot(fpr_l, tpr_l, lw=2.5, color='#1565C0', 
             label=f'LSTM-AE (AUC = {metrics[0]["AUC-ROC"]:.3f})')
    
    # Plot IForest ROC
    fpr_i, tpr_i, _ = roc_curve(y_eval, if_scores)
    plt.plot(fpr_i, tpr_i, lw=2, color='#E65100', ls='--', 
             label=f'Isolation Forest (AUC = {metrics[1]["AUC-ROC"]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Benchmarking: LSTM-Autoencoder vs Isolation Forest', fontweight='bold', fontsize=14)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    
    # 7. Additional Visualizations for IForest
    print("\n[INFO] Generating dedicated plots for Isolation Forest...")
    
    # Confusion Matrix for IForest
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_if = confusion_matrix(y_eval, if_preds)
    ConfusionMatrixDisplay(cm_if, display_labels=['Healthy', 'Disturbed']).plot(
        ax=ax, colorbar=False, cmap='Oranges')
    ax.set_title(f'Isolation Forest - Confusion Matrix\nAUC={metrics[1]["AUC-ROC"]:.3f} | Recall={metrics[1]["Recall"]:.3f}', 
                 fontweight='bold')
    plt.savefig(os.path.join(Cfg.OUT_DIR, 'iforest_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # KDE for IForest
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(if_scores[y_eval==0], ax=ax, fill=True, color='#1565C0', label='Healthy', lw=2)
    sns.kdeplot(if_scores[y_eval==1], ax=ax, fill=True, color='#E65100', label='Disturbed', lw=2)
    ax.axvline(if_thr, color='black', lw=2, ls='--', label=f'Optimal Thr = {if_thr:.3f}')
    ax.set_title('IForest - Anomaly Score Distribution (KDE)', fontweight='bold')
    ax.set_xlabel('Anomaly Score'); ax.set_ylabel('Density')
    ax.legend(); ax.grid(alpha=0.3)
    plt.savefig(os.path.join(Cfg.OUT_DIR, 'iforest_kde_scores.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 8. Comparison Table as CSV for LaTeX
    table_path = os.path.join(Cfg.OUT_DIR, 'benchmarking_metrics.csv')
    df_metrics.to_csv(table_path, index=False)
    print(f"[OK] Metrics CSV saved in: {table_path}")

if __name__ == "__main__":
    main()
