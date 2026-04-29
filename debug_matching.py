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

print("[INFO] Loading Vetted (Clean) Points...")
s_vetted = pd.read_csv('paramo_sano_clean.csv')
d_vetted = pd.read_csv('paramo_destruido_clean.csv')

s_v_coords = np.array([c for c in s_vetted['.geo'].apply(parse_geo) if c])
d_v_coords = np.array([c for c in d_vetted['.geo'].apply(parse_geo) if c])

print(f" [OK] Clean Healthy: {len(s_v_coords)}, Clean Disturbed: {len(d_v_coords)}")

print("[INFO] Loading Original Spectral Data...")
orig_s = pd.read_csv('ndvi_evi_nbr_800_paramo_multitemporal.csv', usecols=['latitude', 'longitude', 'point_id'])
u_orig_s = orig_s.drop_duplicates(['latitude', 'longitude'])
u_orig_s_coords = u_orig_s[['longitude', 'latitude']].values

orig_d = pd.read_csv('ndvi_evi_nbr_paramo_perdida_multitemporal.csv', usecols=['latitude', 'longitude', 'point_id'])
u_orig_d = orig_d.drop_duplicates(['latitude', 'longitude'])
u_orig_d_coords = u_orig_d[['longitude', 'latitude']].values

# Matching strategy: KDTree with tolerance (0.0001 deg ~ 11m)
def get_matches(v_coords, orig_coords):
    tree = KDTree(orig_coords)
    dist, idx = tree.query(v_coords, distance_upper_bound=5e-4) # ~50m tolerance for robustness
    valid = dist < 5e-4
    return valid, idx[valid]

v_s, i_s = get_matches(s_v_coords, u_orig_s_coords)
v_d, i_d = get_matches(d_v_coords, u_orig_d_coords)

print(f" [OK] Matches Healthy: {np.sum(v_s)} / {len(s_v_coords)}")
print(f" [OK] Matches Disturbed: {np.sum(v_d)} / {len(d_v_coords)}")

if np.sum(v_s) > 0:
    matched_ids_s = u_orig_s.iloc[i_s]['point_id'].unique()
    print(f" [OK] Unique Point IDs found (Healthy): {len(matched_ids_s)}")

if np.sum(v_d) > 0:
    matched_ids_d = u_orig_d.iloc[i_d]['point_id'].unique()
    print(f" [OK] Unique Point IDs found (Disturbed): {len(matched_ids_d)}")
