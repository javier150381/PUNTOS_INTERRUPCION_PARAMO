import pandas as pd
import json
import numpy as np
from scipy.spatial import KDTree
import os

def parse_geo(geo_str):
    try:
        geo = json.loads(geo_str.replace('\"\"', '\"'))
        return geo['coordinates']
    except: return None

print("[INFO] Reconciling Spectral Data with Cleaned Points...")

# 1. Load Vetted (Clean) points coordinates
s_vetted = pd.read_csv('paramo_sano_clean.csv')
d_vetted = pd.read_csv('paramo_destruido_clean.csv')

s_v_coords = np.array([c for c in s_vetted['.geo'].apply(parse_geo) if c])
d_v_coords = np.array([c for c in d_vetted['.geo'].apply(parse_geo) if c])

# 2. Load Original Spectral Datasets
print(" [INFO] Loading original time series...")
orig_s = pd.read_csv('ndvi_evi_nbr_800_paramo_multitemporal.csv')
orig_d = pd.read_csv('ndvi_evi_nbr_paramo_perdida_multitemporal.csv')

# 3. Create Unique Points Maps for original data
u_orig_s = orig_s.drop_duplicates(['latitude', 'longitude'])
u_orig_s_coords = u_orig_s[['longitude', 'latitude']].values

u_orig_d = orig_d.drop_duplicates(['latitude', 'longitude'])
u_orig_d_coords = u_orig_d[['longitude', 'latitude']].values

# 4. Perform Spatial Join (KDTree) - 50m tolerance
print(" [INFO] Matching points...")
tree_s = KDTree(u_orig_s_coords)
dist_s, idx_s = tree_s.query(s_v_coords, distance_upper_bound=5e-4)
matched_ids_s = u_orig_s.iloc[idx_s[dist_s < 5e-4]]['point_id'].unique()

tree_d = KDTree(u_orig_d_coords)
dist_d, idx_d = tree_d.query(d_v_coords, distance_upper_bound=5e-4)
matched_ids_d = u_orig_d.iloc[idx_d[dist_d < 5e-4]]['point_id'].unique()

# 5. Filter Spectral Data
s_final = orig_s[orig_s['point_id'].isin(matched_ids_s)]
d_final = orig_d[orig_d['point_id'].isin(matched_ids_d)]

# 6. Save Cleaned Spectral CSVs
s_final.to_csv('sano_spectral_clean.csv', index=False)
d_final.to_csv('perdida_spectral_clean.csv', index=False)

print(f"\n[SUCCESS] New Clean Datasets Generated:")
print(f" - sano_spectral_clean.csv: {len(matched_ids_s)} unique points ({len(s_final)} records)")
print(f" - perdida_spectral_clean.csv: {len(matched_ids_d)} unique points ({len(d_final)} records)")
