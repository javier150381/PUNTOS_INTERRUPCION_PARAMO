import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score, precision_recall_curve
)
from scipy.signal import savgol_filter
import warnings

warnings.filterwarnings('ignore')

class Cfg:
    CSV_SANO    = "ndvi_evi_nbr_800_paramo_multitemporal.csv"
    CSV_PERDIDA = "ndvi_evi_nbr_paramo_perdida_multitemporal.csv"
    FEATURES    = ['NDVI', 'EVI', 'NBR']
    WINDOW      = 24

def suavizar_savitzky_golay(df, columnas):
    w, p = 5, 2
    df_copy = df.copy()
    def apply_savgol(x):
        return savgol_filter(x, window_length=w, polyorder=p) if len(x) >= w else x
    for col in columnas:
        df_copy[col] = df_copy.groupby('point_id')[col].transform(apply_savgol)
    return df_copy

def crear_secuencias_vectorizado(df, features, label_unificado):
    # Asume datos ordenados por point_id y date
    import numpy as np
    X, labels = [], []
    for pid, group in df.groupby('point_id'):
        vals = group[features].values
        if len(vals) < Cfg.WINDOW: continue
        
        shape = (vals.shape[0] - Cfg.WINDOW + 1, Cfg.WINDOW, vals.shape[1])
        strides = (vals.strides[0], vals.strides[0], vals.strides[1])
        X_p = np.lib.stride_tricks.as_strided(vals, shape=shape, strides=strides)
        
        y_p = np.full(X_p.shape[0], label_unificado, dtype=int)
        
        X.append(X_p)
        labels.append(y_p)
        
    if not X: return np.array([]), np.array([])
    return np.vstack(X), np.concatenate(labels)

def main():
    print("\n============================================================")
    print("  BENCHMARK: ISOLATION FOREST vs DEEP LEARNING (PÁRAMO)")
    print("============================================================")

    # 1. Carga
    cols_leer = Cfg.FEATURES + ['point_id', 'date', 'year', 'latitude', 'longitude', 'paramo']
    df_s = pd.read_csv(Cfg.CSV_SANO, usecols=cols_leer).sort_values(['point_id', 'date']).dropna()
    df_p = pd.read_csv(Cfg.CSV_PERDIDA, usecols=cols_leer).sort_values(['point_id', 'date']).dropna()

    # 1.5 Savitzky-Golay
    df_s = suavizar_savitzky_golay(df_s, Cfg.FEATURES)
    df_p = suavizar_savitzky_golay(df_p, Cfg.FEATURES)

    # 2. Escalar (Entrenado en sano únicamente)
    scaler = MinMaxScaler()
    df_s[Cfg.FEATURES] = scaler.fit_transform(df_s[Cfg.FEATURES])
    df_p[Cfg.FEATURES] = scaler.transform(df_p[Cfg.FEATURES])

    # 3. Secuenciar (Asignando explícitamente 0 a Sno, 1 a Pérdida)
    X_s, y_s = crear_secuencias_vectorizado(df_s, Cfg.FEATURES, 0)
    X_p, y_p = crear_secuencias_vectorizado(df_p, Cfg.FEATURES, 1)
    
    # 4. Aplanar Secuencias (Requisito para ML Tradicional)
    # Pasa de (N, 24, 3) a (N, 72)
    X_s_flat = X_s.reshape(X_s.shape[0], -1)
    X_p_flat = X_p.reshape(X_p.shape[0], -1)
    
    # Entrenar en subset de las sanas, evaluar en mixto sano+perdida para equiparar al LSTM
    X_train = X_s_flat

    # Emularemos el tamaño de la evaluación del LSTM original cortando sano en 20000 
    X_s_eval = X_s_flat[:20000]
    y_s_eval = y_s[:20000]
    
    X_eval = np.vstack([X_s_eval, X_p_flat])
    y_eval = np.concatenate([y_s_eval, y_p])
    
    print(f"  Shape Secuencias Sano:     {X_s.shape}  ->  Flatten: {X_s_flat.shape}")
    print(f"  Shape Secuencias Perdida:  {X_p.shape}  ->  Flatten: {X_p_flat.shape}")
    print(f"  Shape Secuencias Eval.:    {X_eval.shape}")

    # 5. Entrenar Isolation Forest
    print("\n  Entrenando Isolation Forest (Novelty Detection)...")
    # contamination='auto' o 0.01 porque en la fase de train SOLO hay datos sanos
    model = IsolationForest(n_estimators=100, max_samples='auto', contamination=0.01, random_state=42)
    model.fit(X_train)
    
    # 6. Predecir y calcular AUC-ROC
    print("  Evaluando conjunto mixto...")
    # decision_function retorna un score donde los NEGATIVOS son anómalos.
    # Invirtamos el signo para que Positivo = Anómalo.
    scores = -model.decision_function(X_eval)
    
    auc = roc_auc_score(y_eval, scores)
    
    # Encontrar F1 Optimo
    precision_curve, recall_curve, thresholds = precision_recall_curve(y_eval, scores)
    # Evitar division por cero
    f1_scores = np.divide(2 * precision_curve * recall_curve, (precision_curve + recall_curve), out=np.zeros_like(precision_curve), where=(precision_curve + recall_curve) != 0)
    
    best_idx = np.argmax(f1_scores)
    best_f1 = f1_scores[best_idx]
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else thresholds[-1]
    best_prec = precision_curve[best_idx]
    best_rec = recall_curve[best_idx]
    
    print("\n============================================================")
    print("  RESULTADOS: ISOLATION FOREST")
    print("============================================================")
    print(f"  AUC-ROC         : {auc:.4f}")
    print(f"  Mejor F1-Score  : {best_f1:.4f}")
    print(f"    - Precisión   : {best_prec:.4f}")
    print(f"    - Recall      : {best_rec:.4f}")
    print(f"  (Umbral de corte: {best_thresh:.4f})")
    print("============================================================\n")

if __name__ == "__main__":
    main()
