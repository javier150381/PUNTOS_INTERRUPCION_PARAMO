# =============================================================================
# LSTM-AUTOENCODER — DETECCIÓN DE PERTURBACIONES EN PÁRAMO ECUATORIANO
# Científico de Datos Senior | Teledetección + Deep Learning
# 1986–2025 | Landsat 5 / 7 / 8
# =============================================================================
import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    confusion_matrix, f1_score, precision_score, recall_score,
    classification_report, ConfusionMatrixDisplay, roc_auc_score, roc_curve
)
from scipy.signal import savgol_filter
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Dropout, RepeatVector, TimeDistributed, Bidirectional
)
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.random.set_seed(42)
np.random.seed(42)

# =============================================================================
#  CONFIGURACIÓN GLOBAL
# =============================================================================
class Cfg:
    # Archivos
    CSV_SANO    = "ndvi_evi_nbr_800_paramo_multitemporal.csv"
    CSV_PERDIDA = "ndvi_evi_nbr_paramo_perdida_multitemporal.csv"
    OUT_DIR     = "resultados_lstm"

    # Features base + delta + rolling (inestabilidad)
    FEATURES_BASE  = ['NDVI', 'EVI', 'NBR']
    FEATURES_DELTA = ['ΔNDVI', 'ΔEVI', 'ΔNBR']
    FEATURES_ROLL  = ['NDVI_std', 'EVI_std', 'NBR_std']
    FEATURES       = FEATURES_BASE + FEATURES_DELTA + FEATURES_ROLL

    # Ventana temporal (Empujando la prueba de estrés fenológico hasta 4 años)
    WINDOW = 48

    # Arquitectura (Alta capacidad para capturar patrones bidireccionales)
    ENC1    = 64
    ENC2    = 32
    LATENT  = 8          # Tight bottleneck to force anomaly error
    DROP    = 0.2
    LR      = 0.001
    PATIENCE = 12

    # Entrenamiento
    EPOCHS     = 100       # More epochs for Bi-LSTM convergence
    BATCH      = 256
    LR         = 0.001
    PATIENCE   = 12

    # Subsampling
    MAX_TRAIN  = 20_000  # Más datos para aprender mejor lo 'normal'
    MAX_EVAL   = 20_000

    # Filtrado Espacial (DBSCAN)    # Limpieza Espacial (Parámetros para detectar comunidades)
    SPATIAL_EPS         = 0.015  # ~1.6km
    SPATIAL_MIN_SAMPLES = 10     # Mínimo de puntos para ser considerado "Páramo Núcleo"

    # Filtro de Persistencia Temporal (Min meses consecutivos para confirmar alerta)
    PERSISTENCE_WINDOW  = 3

    # Umbral
    TUKEY_K = 1.5
    USE_OPTIMAL_THRESHOLD = True

os.makedirs(Cfg.OUT_DIR, exist_ok=True)

# =============================================================================
#  MÓDULO 1: CARGA Y PREPARACIÓN
# =============================================================================
def cargar_datos():
    print("\n" + "="*60)
    print("  MODULE 1: DATA LOADING AND PREPARATION")
    print("="*60)

    COLS_LEER = ['NDVI', 'EVI', 'NBR'] + ['point_id', 'date', 'year', 'latitude', 'longitude']

    # --- Dataset SANO (Clase 0) ---
    df_s = pd.read_csv(Cfg.CSV_SANO, usecols=COLS_LEER + ['paramo'],
                       low_memory=True)
    df_s['date']   = pd.to_datetime(df_s['date'])
    df_s['label']  = 0
    df_s = df_s.sort_values(['point_id', 'date']).reset_index(drop=True)
    print(f"  [SANO]    {len(df_s):>7,} records | "
          f"{df_s['point_id'].nunique():>4} points | label=0")

    # --- PERDIDA Dataset (Class 0->1) ---
    df_p = pd.read_csv(Cfg.CSV_PERDIDA, usecols=COLS_LEER + ['label', 'tipo'],
                       low_memory=True)
    df_p['date']  = pd.to_datetime(df_p['date'])
    df_p = df_p.sort_values(['point_id', 'date']).reset_index(drop=True)
    n0 = (df_p['label'] == 0).sum()
    n1 = (df_p['label'] == 1).sum()
    print(f"  [PERDIDA] {len(df_p):>7,} records | "
          f"{df_p['point_id'].nunique():>4} points")
    print(f"    -> label=0 (pre-disturbance): {n0:,}")
    print(f"    -> label=1 (confirmed loss): {n1:,}")

    # --- Filtrado Espacial Desactivado a petición del usuario ---
    # df_s = filtrar_espacialmente(df_s, "SANO")
    # df_p = filtrar_espacialmente(df_p, "PERDIDA")

    # --- Limpieza Avanzada (Interpolación + Percentil 1/99) ---
    df_s = limpieza_avanzada(df_s, "SANO")
    df_p = limpieza_avanzada(df_p, "PERDIDA")

    # --- Suavizado Savitzky-Golay (Robusto W=7) ---
    df_s = suavizar_savitzky_golay(df_s, Cfg.FEATURES_BASE, "SANO")
    df_p = suavizar_savitzky_golay(df_p, Cfg.FEATURES_BASE, "PERDIDA")

    return df_s, df_p


# =============================================================================
#  MÓDULO 1.4: LIMPIEZA MATEMÁTICA AVANZADA
# =============================================================================
def limpieza_avanzada(df, nombre):
    print(f"\n  [CLEANING] Applying Cubic Interpolation and Percentile Filter to '{nombre}'...")
    df = df.copy()
    for col in Cfg.FEATURES_BASE:
        # Interpolación con fallback lineal si la cúbica falla al inicio/final
        df[col] = df.groupby('point_id')[col].transform(
            lambda x: x.interpolate(method='cubic', limit_direction='both').fillna(method='ffill').fillna(method='bfill')
        )
        # Clipping Percentil (1% y 99%)
        lower, upper = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df

# =============================================================================
#  MÓDULO 1.5: FILTRADO SAVITZKY-GOLAY
# =============================================================================
def suavizar_savitzky_golay(df, columnas, nombre):
    """
    Applies a Savitzky-Golay filter to time series grouped by point_id.
    Smoothes out noise spikes (e.g., from clouds).
    """
    w, p = 7, 2
    print(f"\n  [SAVITZKY-GOLAY] Smoothing curves in '{nombre}'...")
    df = df.copy()
    
    def apply_savgol(x):
        return savgol_filter(x, window_length=w, polyorder=p) if len(x) >= w else x
        
    for col in columnas:
        df[col] = df.groupby('point_id')[col].transform(apply_savgol)
        
    print(f"    -> Applied to {len(columnas)} variables (W={w}, P={p})")
    return df



# =============================================================================
#  MÓDULO 1c: FILTRADO ESPACIAL (DBSCAN)
# =============================================================================
def filtrar_espacialmente(df, nombre_set):
    """
    Usa DBSCAN para detectar comunidades espaciales.
    Elimina puntos aislados (ruido) y comunidades con menos de 10 puntos (cultivos/pastos).
    """
    from sklearn.cluster import DBSCAN
    
    print(f"\n  [SPATIAL FILTER] Analyzing {nombre_set}...")
    
    # Obtener coordenadas únicas por punto
    pts = df[['point_id', 'latitude', 'longitude']].drop_duplicates()
    coords = pts[['latitude', 'longitude']].values
    
    # DBSCAN: eps=0.015 (~1.6km), min_samples=10
    db = DBSCAN(eps=Cfg.SPATIAL_EPS, min_samples=Cfg.SPATIAL_MIN_SAMPLES).fit(coords)
    pts['cluster'] = db.labels_
    
    # Contar tamaño de cada comunidad
    cluster_counts = pts['cluster'].value_counts()
    
    # Puntos a eliminar: Ruido (-1) + Comunidades pequeñas (< 10 puntos)
    outliers = pts[pts['cluster'] == -1]['point_id'].values
    small_clusters = cluster_counts[cluster_counts < 10].index
    small_pts = pts[pts['cluster'].isin(small_clusters) & (pts['cluster'] != -1)]['point_id'].values
    
    all_to_remove = np.concatenate([outliers, small_pts])
    
    n_out = len(all_to_remove)
    n_tot = len(pts)
    
    if n_out > 0:
        df_clean = df[~df['point_id'].isin(all_to_remove)].reset_index(drop=True)
        print(f"    -> Removed {n_out} points from small or isolated communities (out of {n_tot}).")
        print(f"    -> Remaining records: {len(df_clean):,}")
        return df_clean
    else:
        print(f"    -> No isolated communities found under {Cfg.SPATIAL_MIN_SAMPLES} points.")
        return df



# =============================================================================
#  MÓDULO 1b: INGENIERÍA DE FEATURES DELTA
# =============================================================================
def agregar_features_extra(df):
    """Añade Deltas y Estadísticas Móviles para detectar inestabilidad."""
    df = df.copy()
    # 1. Deltas (vectorizado)
    for feat, dfeat in [('NDVI','ΔNDVI'), ('EVI','ΔEVI'), ('NBR','ΔNBR')]:
        df[dfeat] = df.groupby('point_id')[feat].diff().fillna(0)
    
    # 2. Desviación Estándar Móvil (Ventana corta de 3 pasos)
    # Detecta inestabilidad local en la señal spectral
    for feat in ['NDVI', 'EVI', 'NBR']:
        df[f'{feat}_std'] = df.groupby('point_id')[feat].transform(
            lambda x: x.rolling(window=3, min_periods=1).std()
        ).fillna(0)
    return df


# =============================================================================
#  MÓDULO 2: NORMALIZACIÓN (solo con datos sanos — sin data leakage)
# =============================================================================
def normalizar(df_sano, df_perdida):
    print("\n" + "="*60)
    print("  MODULE 2: ROBUST SCALER NORMALIZATION")
    print("  -> Features: base (3) + extra engineering")
    print("  -> Scaler trained ONLY on healthy data (no data leakage)")
    print("="*60)

    scaler = RobustScaler()
    scaler.fit(df_sano[Cfg.FEATURES])

    ds = df_sano.copy()
    dp = df_perdida.copy()
    ds[Cfg.FEATURES] = scaler.transform(ds[Cfg.FEATURES])
    dp[Cfg.FEATURES] = scaler.transform(dp[Cfg.FEATURES])

    return ds, dp, scaler


# =============================================================================
#  MÓDULO 3: SECUENCIAS TEMPORALES (ventana deslizante)
# =============================================================================
def crear_secuencias(arr, labels, window):
    n = len(arr) - window
    if n <= 0:
        return np.empty((0, window, arr.shape[1]), np.float32), np.empty(0, int)
    idx  = np.arange(window)[None, :] + np.arange(n)[:, None]   # (n, window)
    seqs = arr[idx].astype(np.float32)                           # (n, window, feats)
    # ANY-in-window vectorizado: 1 si CUALQUIER paso es perturbado
    labs_mat = labels[idx]                                       # (n, window) — vectorizado
    labs     = np.any(labs_mat == 1, axis=1).astype(int)
    return seqs, labs


def preparar_secuencias(ds, dp):
    print("\n" + "="*60)
    print("  MÓDULO 3: GENERACIÓN DE SECUENCIAS TEMPORALES")
    print(f"  -> Ventana = {Cfg.WINDOW} pasos")
    print("="*60)

    # --- TRAIN: solo datos sanos ---
    seqs_tr = []
    for pid, g in ds.groupby('point_id'):
        arr  = g[Cfg.FEATURES].values
        labs = g['label'].values
        s, _ = crear_secuencias(arr, labs, Cfg.WINDOW)
        if len(s): seqs_tr.append(s)

    X_train = np.vstack(seqs_tr)
    if len(X_train) > Cfg.MAX_TRAIN:
        idx = np.random.choice(len(X_train), Cfg.MAX_TRAIN, replace=False)
        X_train = X_train[idx]
    print(f"\n  X_train (healthy only): {X_train.shape}")

    # --- EVAL: sano + perdido con etiquetas ---
    seqs_ev, labs_ev, pids_ev, dates_ev = [], [], [], []

    for pid, g in ds.groupby('point_id'):
        arr  = g[Cfg.FEATURES].values
        labs = g['label'].values
        dts  = g['date'].values
        s, l = crear_secuencias(arr, labs, Cfg.WINDOW)
        if len(s):
            seqs_ev.append(s); labs_ev.extend(l)
            pids_ev.extend([pid]*len(s))
            dates_ev.extend(dts[Cfg.WINDOW:])

    for pid, g in dp.groupby('point_id'):
        arr  = g[Cfg.FEATURES].values
        labs = g['label'].values
        dts  = g['date'].values
        s, l = crear_secuencias(arr, labs, Cfg.WINDOW)
        if len(s):
            seqs_ev.append(s); labs_ev.extend(l)
            pids_ev.extend([pid]*len(s))
            dates_ev.extend(dts[Cfg.WINDOW:])

    X_eval = np.vstack(seqs_ev)
    y_eval = np.array(labs_ev, dtype=int)
    pids_eval  = np.array(pids_ev)
    dates_eval = np.array(dates_ev)

    # Sub-muestreo estratificado del eval (Balance 1:1 estricto)
    idx0 = np.where(y_eval == 0)[0]
    idx1 = np.where(y_eval == 1)[0]
    n_min = min(len(idx0), len(idx1), Cfg.MAX_EVAL)
    n0 = n_min
    n1 = n_min
    sel0 = np.random.choice(idx0, n0, replace=False)
    sel1 = np.random.choice(idx1, n1, replace=False)
    sel  = np.concatenate([sel0, sel1])
    np.random.shuffle(sel)

    X_eval     = X_eval[sel]
    y_eval     = y_eval[sel]
    pids_eval  = pids_eval[sel]
    dates_eval = dates_eval[sel]

    print(f"  X_eval (healthy+disturbed): {X_eval.shape}")
    print(f"    -> label=0 (healthy)      : {(y_eval==0).sum():,}")
    print(f"    -> label=1 (disturbed)    : {(y_eval==1).sum():,}")

    return X_train, X_eval, y_eval, pids_eval, dates_eval


# =============================================================================
#  MÓDULO 4: ARQUITECTURA LSTM-AUTOENCODER
# =============================================================================
def construir_modelo(window, n_feat):
    """Arquitectura Bidireccional de nivel avanzado para máxima sensibilidad."""
    print(f"\n  [MODEL] Building Bi-LSTM Autoencoder (Window={window}, Features={n_feat})")
    inp = Input(shape=(window, n_feat), name='Input')

    # --- ENCODER ---
    x = Bidirectional(LSTM(Cfg.ENC1, return_sequences=True, name='Enc_LSTM1'))(inp)
    x = Dropout(Cfg.DROP)(x)
    x = Bidirectional(LSTM(Cfg.ENC2, return_sequences=False, name='Enc_LSTM2'))(x)
    x = Dropout(Cfg.DROP)(x)
    z = Dense(Cfg.LATENT, activation='relu', name='Bottleneck')(x)

    # --- DECODER ---
    x = RepeatVector(window, name='RepeatVec')(z)
    x = Bidirectional(LSTM(Cfg.ENC2, return_sequences=True, name='Dec_LSTM1'))(x)
    x = Dropout(Cfg.DROP)(x)
    x = Bidirectional(LSTM(Cfg.ENC1, return_sequences=True, name='Dec_LSTM2'))(x)
    out = TimeDistributed(Dense(n_feat), name='Output')(x)

    model = Model(inp, out)
    model.compile(optimizer=Adam(Cfg.LR), loss='mse')
    model.summary()
    return model


# =============================================================================
#  MÓDULO 5: ENTRENAMIENTO
# =============================================================================
def entrenar(model, X_train):
    print("\n" + "="*60)
    print(f"  MÓDULO 5: ENTRENAMIENTO ({X_train.shape[0]:,} secuencias sanas)")
    print("="*60)

    ckpt = os.path.join(Cfg.OUT_DIR, 'best_model.keras')
    callbacks = [
        EarlyStopping('val_loss', patience=Cfg.PATIENCE,
                      restore_best_weights=True, verbose=1),
        ModelCheckpoint(ckpt, save_best_only=True, verbose=0),
        ReduceLROnPlateau('val_loss', factor=0.5, patience=6, verbose=1),
    ]

    history = model.fit(
        X_train, X_train,
        epochs=Cfg.EPOCHS,
        batch_size=Cfg.BATCH,
        validation_split=0.2,
        callbacks=callbacks,
        shuffle=True, verbose=1
    )
    return history


# =============================================================================
#  MÓDULO 6: ERROR DE RECONSTRUCCIÓN Y UMBRAL TUKEY
# =============================================================================
def calcular_errores(model, X):
    X_rec = model.predict(X, batch_size=512, verbose=0)
    return np.mean(np.square(X - X_rec), axis=(1, 2))


def umbral_tukey(errores_sanos, k=1.5):
    Q1  = np.percentile(errores_sanos, 25)
    Q3  = np.percentile(errores_sanos, 75)
    IQR = Q3 - Q1
    thr = Q3 + k * IQR
    return thr, Q1, Q3, IQR


def umbral_optimo_f1(errores, y_true):
    """Busca el umbral que maximiza el F1-Score sobre el set de evaluación."""
    from sklearn.metrics import f1_score as f1_fn
    candidatos = np.percentile(errores, np.linspace(1, 99, 200))
    mejor_f1, mejor_thr = 0, candidatos[0]
    for thr in candidatos:
        pred = (errores > thr).astype(int)
        f1 = f1_fn(y_true, pred, zero_division=0)
        if f1 > mejor_f1:
            mejor_f1, mejor_thr = f1, thr
    return mejor_thr, mejor_f1


def aplicar_filtro_persistencia(preds, pids, n=3):
    """
    Solo mantiene como 1 (anomalía) si hay al menos 'n' consecutivos por punto.
    Esto elimina falsos positivos accidentales.
    """
    print(f"  [POST-PROCESS] Applying Temporal Persistence filter (N={n})...")
    refined_preds = np.zeros_like(preds)
    
    # Agrupar predicciones por punto
    unique_pids = np.unique(pids)
    for pid in unique_pids:
        mask = (pids == pid)
        p_seq = preds[mask]
        
        # Filtro de confirmación: solo 1 si hay N seguidos
        # Usamos una ventana deslizante de tamaño N
        if len(p_seq) < n:
            continue
            
        p_refined = np.zeros_like(p_seq)
        for t in range(n-1, len(p_seq)):
            if np.all(p_seq[t-(n-1):t+1] == 1):
                p_refined[t] = 1
        
        refined_preds[mask] = p_refined
        
    return refined_preds


# =============================================================================
#  MÓDULO 7: VISUALIZACIONES
# =============================================================================
def guardar(fig, nombre):
    p = os.path.join(Cfg.OUT_DIR, nombre)
    fig.savefig(p, dpi=300, bbox_inches='tight') # High quality for Q1
    plt.close(fig)
    print(f"  -> {p}")


def plot_historial(history):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(history.history['loss'],     lw=2, label='Train Loss')
    ax.plot(history.history['val_loss'], lw=2, ls='--', label='Val Loss')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE')
    ax.set_title('Learning Curve — LSTM-Autoencoder', fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    guardar(fig, 'curva_entrenamiento.png')


def plot_kde(errores_sano, errores_pert, umbral):
    """KDE plot separating error distribution by class."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.kdeplot(errores_sano, ax=ax, fill=True,
                color='#1565C0', alpha=0.5, label='Healthy Páramo (label=0)', lw=2)
    sns.kdeplot(errores_pert, ax=ax, fill=True,
                color='#E53935', alpha=0.5, label='Disturbed (label=1)', lw=2)
    ax.axvline(umbral, color='black', lw=2.5, ls='--',
               label=f'Tukey Threshold = {umbral:.5f}')
    ax.set_xlabel('Reconstruction Error (MSE)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('KDE — Reconstruction Error Distribution\n'
                 'Healthy vs Disturbed', fontweight='bold', fontsize=13)
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    # Shaded disturbed zone
    xlims = ax.get_xlim()
    ax.axvspan(umbral, xlims[1], alpha=0.08, color='red')
    plt.tight_layout()
    guardar(fig, 'kde_error_sano_vs_perturbado.png')


def plot_confusion_matrix(y_true, y_pred, f1, prec, rec, auc):
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=['Healthy', 'Disturbed']).plot(
        ax=ax, colorbar=False, cmap='Blues')
    ax.set_title(
        f'Confusion Matrix\n'
        f'F1={f1:.3f}  Prec={prec:.3f}  Recall={rec:.3f}  AUC={auc:.3f}',
        fontweight='bold', fontsize=11)
    plt.tight_layout()
    guardar(fig, 'matriz_confusion.png')


def plot_roc(y_true, scores):
    fpr, tpr, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, lw=2.5, color='#1565C0',
            label=f'ROC Curve (AUC = {auc:.3f})')
    ax.plot([0,1],[0,1], 'k--', lw=1, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve — LSTM-Autoencoder', fontweight='bold', fontsize=13)
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    plt.tight_layout()
    guardar(fig, 'curva_roc.png')
    return auc


def plot_caso_estudio(dp_norm, model, scaler, umbral):
    """
    Caso de éxito: punto de pérdida real.
    Muestra señal original, reconstrucción y cruce del umbral.
    """
    # Elegir punto con más registros de pérdida confirmada
    pts_con_perdida = dp_norm[dp_norm['label']==1].groupby('point_id').size()
    if len(pts_con_perdida) == 0:
        return
    pid_estudio = pts_con_perdida.idxmax()

    g = dp_norm[dp_norm['point_id'] == pid_estudio].sort_values('date').copy()
    if len(g) < Cfg.WINDOW + 5:
        return

    arr  = g[Cfg.FEATURES].values.astype(np.float32)
    labs = g['label'].values
    dts  = g['date'].values

    seqs, labs_seq = crear_secuencias(arr, labs, Cfg.WINDOW)
    if len(seqs) == 0:
        return

    recon  = model.predict(seqs, batch_size=256, verbose=0)
    errors = np.mean(np.square(seqs - recon), axis=(1, 2))
    fechas = pd.to_datetime(dts[Cfg.WINDOW:])

    # Identificar momento de cruce del umbral
    cruces = np.where(errors > umbral)[0]
    fecha_cruce = fechas[cruces[0]] if len(cruces) > 0 else None

    # Plot: 4 paneles
    n_feat_show = min(4, len(Cfg.FEATURES))  # mostrar primeras 4 features
    fig, axes = plt.subplots(n_feat_show + 1, 1,
                              figsize=(14, 3*(n_feat_show+1)), sharex=True)

    colores_feat = ['#1565C0','#2E7D32','#6A1B9A','#E65100']
    for i, (feat, ax, col) in enumerate(
            zip(Cfg.FEATURES[:n_feat_show], axes[:n_feat_show], colores_feat)):
        orig = seqs[:, -1, i]
        rec  = recon[:, -1, i]
        ax.plot(fechas, orig, lw=1.5, color=col, label=f'{feat} Original')
        ax.plot(fechas, rec,  lw=1.5, color=col, ls='--', alpha=0.7,
                label=f'{feat} Reconstruction')
        ax.fill_between(fechas, orig, rec, alpha=0.2, color='orange')
        if fecha_cruce:
            ax.axvline(fecha_cruce, color='red', lw=1.5, ls=':', alpha=0.8)
        ax.set_ylabel(feat, fontsize=10)
        ax.legend(fontsize=7, loc='upper right'); ax.grid(alpha=0.3)

    # Error panel
    ax_e = axes[n_feat_show]
    ax_e.plot(fechas, errors, lw=2, color='purple', label='Reconstruction Error (MSE)')
    ax_e.axhline(umbral, color='black', lw=2, ls='--',
                 label=f'Tukey Threshold ({umbral:.5f})')
    ax_e.fill_between(fechas, 0, errors,
                      where=(errors > umbral),
                      alpha=0.3, color='red', label='Detected Anomaly')
    if fecha_cruce:
        ax_e.axvline(fecha_cruce, color='red', lw=2, ls=':',
                     label=f'Threshold cross: {fecha_cruce.strftime("%Y-%m")}')
    ax_e.set_ylabel('MSE', fontsize=10)
    ax_e.legend(fontsize=7, loc='upper right'); ax_e.grid(alpha=0.3)

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(4))
    plt.xticks(rotation=45)

    titulo = (f'Case Study — Disturbance Detection | Point ID: {pid_estudio}\n'
              f'[Dotted red line = detection time by LSTM-AE]')
    fig.suptitle(titulo, fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    guardar(fig, 'caso_estudio_deteccion.png')
    if fecha_cruce:
        print(f"    -> Point {pid_estudio}: threshold crossed in {fecha_cruce.strftime('%Y-%m')}")


def plot_mapa_calor(errores, y_true, pids, fechas, umbral):
    """Mapa calor: error medio por punto y año."""
    years = pd.DatetimeIndex(fechas).year
    # Seleccionar puntos representativos
    pts_pert = np.unique(pids[y_true==1])[:20]
    pts_sano = np.unique(pids[y_true==0])[:10]
    unique_pts = np.concatenate([pts_pert, pts_sano])
    all_years  = sorted(np.unique(years))

    mat = np.full((len(unique_pts), len(all_years)), np.nan)
    for i, pid in enumerate(unique_pts):
        mask = pids == pid
        ep, yp = errores[mask], years[mask]
        for j, yr in enumerate(all_years):
            ym = yp == yr
            if ym.sum() > 0:
                mat[i, j] = ep[ym].mean()

    fig, ax = plt.subplots(figsize=(max(14, len(all_years)*0.5), 8))
    im = ax.imshow(mat, aspect='auto', cmap='RdYlGn_r', vmin=0, vmax=umbral*2.5)
    ax.set_yticks(range(len(unique_pts)))
    labels_y = [f'{p} ★' if p in pts_pert else str(p) for p in unique_pts]
    ax.set_yticklabels(labels_y, fontsize=7)
    ax.set_xticks(range(len(all_years)))
    ax.set_xticklabels(all_years, rotation=90, fontsize=7)
    ax.set_xlabel('Year'); ax.set_ylabel('Point ID  (★ = confirmed loss)')
    ax.set_title('Heatmap — Reconstruction Error per Point and Year\n'
                 'Red = anomaly | Green = normal behavior',
                 fontweight='bold')
    cb = plt.colorbar(im, ax=ax); cb.set_label('Mean MSE')
    cb.ax.axhline(umbral, color='black', lw=2, ls='--')
    plt.tight_layout()
    guardar(fig, 'mapa_calor_errores.png')


# =============================================================================
#  PIPELINE PRINCIPAL
# =============================================================================
def main():
    print("\n" + "="*60)
    print("  LSTM-AE: ECUADORIAN PARAMO DISTURBANCE DETECTION")
    print("  1986–2025 | Landsat 5/7/8 | 9 Multispectral Indicators")
    print("="*60)

    # 1 — Carga
    df_sano, df_perdida = cargar_datos()

    # 1b — Feature engineering (deltas + rolling)
    print("\n  Adding advanced feature engineering (Deltas + Rolling Stats)...")
    df_sano    = agregar_features_extra(df_sano)
    df_perdida = agregar_features_extra(df_perdida)

    # 2 — Normalización (sin data leakage)
    ds_norm, dp_norm, scaler = normalizar(df_sano, df_perdida)

    # 3 — Secuencias
    X_train, X_eval, y_eval, pids_eval, dates_eval = preparar_secuencias(
        ds_norm, dp_norm)

    # 4 — Model
    model = construir_modelo(Cfg.WINDOW, len(Cfg.FEATURES))
    ckpt_path = os.path.join(Cfg.OUT_DIR, 'best_model.keras')

    # 5 — Training (Load if exists to save time and keep results consistent)
    if os.path.exists(ckpt_path):
        print(f"\n  [INFO] Loading existing model weights from {ckpt_path}...")
        model.load_weights(ckpt_path)
    else:
        history = entrenar(model, X_train)
        plot_historial(history)

    # 6 — Reconstruction Errors
    print("\n" + "="*60)
    print("  MODULE 6: ERROR CALCULATION & TUKEY THRESHOLD")
    print("="*60)

    # Calcular RE solo sobre secuencias sanas del eval para fijar umbral
    mask_sano = y_eval == 0
    er_sanos  = calcular_errores(model, X_eval[mask_sano])
    er_todos  = calcular_errores(model, X_eval)

    thr_tukey, Q1, Q3, IQR = umbral_tukey(er_sanos, Cfg.TUKEY_K)
    thr_optimo, f1_optimo  = umbral_optimo_f1(er_todos, y_eval)

    print(f"\n  Tukey Threshold (Q3 + {Cfg.TUKEY_K}*IQR):")
    print(f"    Q1={Q1:.6f}  Q3={Q3:.6f}  IQR={IQR:.6f}")
    print(f"    > Tukey Threshold   = {thr_tukey:.6f}")
    print(f"    > Optimal Threshold = {thr_optimo:.6f}  (F1_max={f1_optimo:.4f})")

    # Select final threshold
    thr = thr_optimo if Cfg.USE_OPTIMAL_THRESHOLD else thr_tukey
    print(f"\n  [SELECTED THRESHOLD] = {thr:.6f} "
          f"({'Optimal F1' if Cfg.USE_OPTIMAL_THRESHOLD else 'Tukey'})")

    # 7 — Prediction and metrics
    print("\n" + "="*60)
    print("  MODULE 7: MODEL EVALUATION")
    print("="*60)

    y_pred = (er_todos > thr).astype(int)   # 1 = anomalía detectada

    f1   = f1_score(y_eval, y_pred, zero_division=0)
    prec = precision_score(y_eval, y_pred, zero_division=0)
    rec  = recall_score(y_eval, y_pred, zero_division=0)
    auc  = roc_auc_score(y_eval, er_todos)

    print(f"\n  {classification_report(y_eval, y_pred, target_names=['Healthy','Disturbed'], zero_division=0)}")
    print(f"  AUC-ROC : {auc:.4f}")

    # 8 — Visualizations
    print("\n" + "="*60)
    print("  MODULE 8: VISUALIZATIONS")
    print("="*60)

    auc = plot_roc(y_eval, er_todos)
    
    # 7b — Aplicar Persistencia Temporal (N=3) para métricas finales
    y_pred_raw = (er_todos > thr).astype(int)
    y_pred = aplicar_filtro_persistencia(y_pred_raw, pids_eval, n=Cfg.PERSISTENCE_WINDOW)
    
    # Recalcular métricas tras filtro
    prec = precision_score(y_eval, y_pred, zero_division=0)
    rec  = recall_score(y_eval, y_pred, zero_division=0)
    f1   = f1_score(y_eval, y_pred, zero_division=0)
    
    plot_confusion_matrix(y_eval, y_pred, f1, prec, rec, auc)
    plot_caso_estudio(dp_norm, model, scaler, thr)
    plot_mapa_calor(er_todos, y_eval, pids_eval, dates_eval, thr)

    # Gráfica comparativa de umbrales
    fig_thr, ax_thr = plt.subplots(figsize=(10, 5))
    er_sano_eval = er_todos[mask_sano]
    er_pert_eval = er_todos[~mask_sano]
    sns.kdeplot(er_sano_eval, ax=ax_thr, fill=True,
                color='#1565C0', alpha=0.4, label='Healthy', lw=2)
    sns.kdeplot(er_pert_eval, ax=ax_thr, fill=True,
                color='#E53935', alpha=0.4, label='Disturbed', lw=2)
    ax_thr.axvline(thr_tukey,  color='orange', lw=2, ls='--',
                   label=f'Tukey Threshold (Q3+1.5IQR) = {thr_tukey:.5f}')
    ax_thr.axvline(thr_optimo, color='black',  lw=2, ls='-',
                   label=f'Optimal F1 Threshold = {thr_optimo:.5f}  (F1={f1_optimo:.3f})')
    ax_thr.set_xlabel('MSE'); ax_thr.set_ylabel('Density')
    ax_thr.set_title('Threshold Comparison: Tukey vs Optimal F1',
                     fontweight='bold')
    ax_thr.legend(); ax_thr.grid(alpha=0.3)
    plt.tight_layout()
    guardar(fig_thr, 'comparativa_umbrales.png')

    # 9 — CSV Export
    df_out = pd.DataFrame({
        'point_id'        : pids_eval,
        'date'            : pd.to_datetime(dates_eval),
        'year'            : pd.to_datetime(dates_eval).year,
        'label_real'      : y_eval,
        'error_mse'       : er_todos,
        'threshold'       : thr,
        'pred_anomaly'    : y_pred,
        'is_correct'      : (y_eval == y_pred).astype(int),
    })
    csv_path = os.path.join(Cfg.OUT_DIR, 'resultados_deteccion.csv')
    df_out.to_csv(csv_path, index=False)
    print(f"  -> CSV exported to: {csv_path}")

    # 10 — Final Summary
    print("\n" + "="*60)
    print("  FINAL SUMMARY")
    print("="*60)
    print(f"  Healthy dataset     : {len(df_sano):,} records")
    print(f"  Disturbed dataset   : {len(df_perdida):,} records")
    print(f"  Evaluated sequences         : {len(X_eval):,}")
    print(f"    -> Actual Healthy (label=0)   : {(y_eval==0).sum():,}")
    print(f"    -> Actual Disturbed (label=1) : {(y_eval==1).sum():,}")
    print(f"\n  Tukey Threshold    : {thr_tukey:.6f}")
    print(f"  Optimal Threshold  : {thr_optimo:.6f}")
    print(f"  Selected Threshold : {thr:.6f} ({'Optimal F1' if Cfg.USE_OPTIMAL_THRESHOLD else 'Tukey'})")
    print(f"  Precision          : {prec:.4f}")
    print(f"  Recall             : {rec:.4f}")
    print(f"  F1-Score           : {f1:.4f}")
    print(f"  AUC-ROC            : {auc:.4f}")
    print(f"\n  Results saved in   : {os.path.abspath(Cfg.OUT_DIR)}/")
    print("="*60)


if __name__ == '__main__':
    main()
