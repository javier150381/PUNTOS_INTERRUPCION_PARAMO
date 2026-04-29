# =============================================================================
# FINAL BENCHMARKING: LSTM-AE VS ISOLATION FOREST VS BFAST-LITE
# Comparison of Anomaly Detection Models for Paramo Disturbances
# =============================================================================
import os, warnings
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
    preparar_secuencias, construir_modelo, calcular_errores, 
    umbral_optimo_f1, aplicar_filtro_persistencia
)

warnings.filterwarnings('ignore')
np.random.seed(42)

# =============================================================================
# BFAST-LITE CLASS (Implementation of Harmonic Regression for Time Series)
# =============================================================================
class BFASTLite:
    def __init__(self, period=12):
        self.period = period
        self.coeffs = None

    def _get_harmonic_matrix(self, n):
        t = np.arange(n)
        ones = np.ones(n)
        sin1 = np.sin(2 * np.pi * t / self.period)
        cos1 = np.cos(2 * np.pi * t / self.period)
        sin2 = np.sin(4 * np.pi * t / self.period)
        cos2 = np.cos(4 * np.pi * t / self.period)
        return np.column_stack([ones, t, sin1, cos1, sin2, cos2])

    def fit(self, X):
        """Fits harmonic model to healthy training sequences (X: N, Window, Features)"""
        # We focus on NDVI (assume index 0 or find it)
        # For simplicity, we assume index 0 is NDVI (check Cfg.FEATURES)
        ndvi_idx = 0
        X_ndvi = X[:, :, ndvi_idx] # (N, Window)
        
        # Flatten and fit a single global harmonic profile for "Healthy Paramo"
        # Or fit per-sequence and average? Standard BFAST fits per pixel.
        # Here we fit a global characteristic profile for healthy behavior.
        y = X_ndvi.flatten()
        A = np.tile(self._get_harmonic_matrix(X.shape[1]), (X.shape[0], 1))
        
        self.coeffs, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        print(f"  [BFAST] Harmonic model fitted. Coeffs: {self.coeffs}")

    def predict_score(self, X):
        """Calculates reconstruction error (residues) for evaluation sequences"""
        ndvi_idx = 0
        X_ndvi = X[:, :, ndvi_idx]
        A = self._get_harmonic_matrix(X.shape[1])
        y_pred = A @ self.coeffs  # (Window,)
        
        # Mean Squared Error between original NDVI and harmonic prediction
        errors = np.mean((X_ndvi - y_pred)**2, axis=1)
        return errors

def main():
    print("\n" + "="*80)
    print("  FINAL TRI-MODEL BENCHMARKING: LSTM-AE vs IForest vs BFAST-Lite")
    print("="*80)

    # 1. Data Preparation
    df_sano, df_perdida = cargar_datos()
    df_sano = agregar_features_extra(df_sano)
    df_perdida = agregar_features_extra(df_perdida)
    
    ds_norm, dp_norm, _ = normalizar(df_sano, df_perdida)
    # Note: prepare_sequences returns (N, Window, Features) + metadata
    X_train, X_eval, y_eval, pids_eval, dates_eval = preparar_secuencias(ds_norm, dp_norm)

    # 2. Reshape patterns for Isolation Forest (Flatten sequences)
    n_train, win, feat = X_train.shape
    X_train_flat = X_train.reshape(n_train, win * feat)
    X_eval_flat = X_eval.reshape(X_eval.shape[0], win * feat)

    # 3. Initialize Models
    # --- MODEL 1: LSTM-AE ---
    lstm_ae = construir_modelo(Cfg.WINDOW, len(Cfg.FEATURES))
    ckpt_path = os.path.join(Cfg.OUT_DIR, 'best_model.keras')
    if os.path.exists(ckpt_path):
        lstm_ae.load_weights(ckpt_path)
    else:
        print(" [!] Train model first.") ; return

    # --- MODEL 2: IForest ---
    iforest = IsolationForest(n_estimators=200, contamination=0.1, random_state=42, n_jobs=-1)
    
    # --- MODEL 3: BFAST-Lite ---
    bfast = BFASTLite(period=12) # monthly approx

    # 4. Training
    print("\n[INFO] Training Baseline models...")
    iforest.fit(X_train_flat)
    bfast.fit(X_train)

    # 5. Predictions (Anomaly Scores)
    print("\n[INFO] Calculating Anomaly Scores...")
    # Higher score = more anomalous
    s_lstm   = calcular_errores(lstm_ae, X_eval)
    s_iforet = -iforest.decision_function(X_eval_flat)
    s_bfast  = bfast.predict_score(X_eval)

    # 6. Metric Evaluation (Optimal Threshold for each)
    results = []
    scores_dict = {
        "LSTM-Autoencoder": s_lstm,
        "Isolation Forest": s_iforet,
        "BFAST-Lite (NDVI)": s_bfast
    }
    
    colors = ['#1565C0', '#E65100', '#2E7D32'] # Blue, Orange, Green
    plt.figure(figsize=(10, 8))

    for i, (name, scores) in enumerate(scores_dict.items()):
        thr, f1_max = umbral_optimo_f1(scores, y_eval)
        
        # Original predictions
        preds_raw = (scores > thr).astype(int)
        
        # NEW: Apply Temporal Persistence Filter (N=3)
        preds = aplicar_filtro_persistencia(preds_raw, pids_eval, n=Cfg.PERSISTENCE_WINDOW)
        
        auc  = roc_auc_score(y_eval, scores)
        prec = precision_score(y_eval, preds, zero_division=0)
        rec  = recall_score(y_eval, preds, zero_division=0)
        
        # Re-calculate F1 with filtered preds
        f1_filt = f1_score(y_eval, preds, zero_division=0)
        
        results.append({
            "Model": name, "AUC-ROC": auc, "F1-Score": f1_filt, 
            "Precision": prec, "Recall": rec
        })
        
        # Plot ROC
        fpr, tpr, _ = roc_curve(y_eval, scores)
        plt.plot(fpr, tpr, lw=2.5 if i==0 else 2, color=colors[i],
                 label=f'{name} (AUC = {auc:.3f})',
                 ls='-' if i==0 else '--')

    # 7. Final visualization
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.3)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Final Benchmarking: LSTM-AE vs Baselines (IForest, BFAST)', fontweight='bold', fontsize=14)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    out_path = os.path.join(Cfg.OUT_DIR, 'final_benchmarking_roc.png')
    plt.savefig(out_path, dpi=300, bbox_inches='tight') # High quality
    plt.close()
    print(f"\n[OK] Final ROC comparison saved in: {out_path}")

    # --- MODEL 2: Isolation Forest plots ---
    print("\n[INFO] Generating dedicated plots for Isolation Forest...")
    if_thr, _ = umbral_optimo_f1(s_iforet, y_eval)
    if_preds = (s_iforet > if_thr).astype(int)
    
    # Confusion Matrix for IForest
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_if = confusion_matrix(y_eval, if_preds)
    ConfusionMatrixDisplay(cm_if, display_labels=['Healthy', 'Disturbed']).plot(
        ax=ax, colorbar=False, cmap='Oranges')
    ax.set_title(f'Isolation Forest - Confusion Matrix\nAUC={results[1]["AUC-ROC"]:.3f} | Recall={results[1]["Recall"]:.3f}', 
                 fontweight='bold')
    plt.savefig(os.path.join(Cfg.OUT_DIR, 'iforest_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # KDE for IForest
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(s_iforet[y_eval==0], ax=ax, fill=True, color='#1565C0', label='Healthy', lw=2)
    sns.kdeplot(s_iforet[y_eval==1], ax=ax, fill=True, color='#E65100', label='Disturbed (Anomaly)', lw=2)
    ax.axvline(if_thr, color='black', lw=2, ls='--', label=f'Optimal Thr = {if_thr:.3g}')
    ax.set_title('Isolation Forest - Anomaly Score Distribution (KDE)', fontweight='bold')
    ax.set_xlabel('Anomaly Score'); ax.set_ylabel('Density')
    ax.legend(); ax.grid(alpha=0.3)
    plt.savefig(os.path.join(Cfg.OUT_DIR, 'iforest_kde_scores.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # --- MODEL 3: BFAST-Lite plots ---
    print("\n[INFO] Generating dedicated plots for BFAST-Lite...")
    
    # Confusion Matrix for BFAST
    thr_bf, _ = umbral_optimo_f1(s_bfast, y_eval)
    preds_bf = (s_bfast > thr_bf).astype(int)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_bf = confusion_matrix(y_eval, preds_bf)
    ConfusionMatrixDisplay(cm_bf, display_labels=['Healthy', 'Disturbed']).plot(
        ax=ax, colorbar=False, cmap='Greens')
    ax.set_title(f'BFAST Monitor (Lite) - Confusion Matrix\nAUC={results[2]["AUC-ROC"]:.3f} | Recall={results[2]["Recall"]:.3f}', 
                 fontweight='bold')
    plt.savefig(os.path.join(Cfg.OUT_DIR, 'bfast_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # KDE for BFAST
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(s_bfast[y_eval==0], ax=ax, fill=True, color='#1565C0', label='Healthy', lw=2)
    sns.kdeplot(s_bfast[y_eval==1], ax=ax, fill=True, color='#2E7D32', label='Disturbed (Anomaly)', lw=2)
    ax.axvline(thr_bf, color='black', lw=2, ls='--', label=f'Optimal Thr = {thr_bf:.3g}')
    ax.set_title('BFAST-Lite - Anomaly Score Distribution (Residues KDE)', fontweight='bold')
    ax.set_xlabel('Mean Squared Residue (NDVI)'); ax.set_ylabel('Density')
    ax.legend(); ax.grid(alpha=0.3)
    plt.savefig(os.path.join(Cfg.OUT_DIR, 'bfast_kde_scores.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 8. Tables
    df_res = pd.DataFrame(results)
    print("\nFINAL METRIC COMPARISON:")
    print(df_res.to_string(index=False))
    
    csv_path = os.path.join(Cfg.OUT_DIR, 'final_comparison_metrics.csv')
    df_res.to_csv(csv_path, index=False)
    print(f"\n[OK] Metrics CSV saved in: {csv_path}")

if __name__ == "__main__":
    main()
