import pandas as pd
import json
import os

print("[INFO] Starting Data Reconciliation...")

def parse_geo(geo_str):
    try:
        # GEE exports usually have double double quotes
        geo = json.loads(geo_str.replace('\"\"', '\"'))
        return round(geo['coordinates'][0], 6), round(geo['coordinates'][1], 6)
    except:
        return None

# 1. Load Clean Points
s_clean = pd.read_csv('paramo_sano_clean.csv')
d_clean = pd.read_csv('paramo_destruido_clean.csv')

s_coords_set = set(s_clean['.geo'].apply(parse_geo))
d_coords_set = set(d_clean['.geo'].apply(parse_geo))

print(f" [OK] Clean points loaded: {len(s_coords_set)} Healthy, {len(d_coords_set)} Disturbed.")

# 2. Load Original Spectral Data (Streaming to save memory if needed)
print(" [INFO] Filtering Healthy spectral data...")
orig_s = pd.read_csv('ndvi_evi_nbr_800_paramo_multitemporal.csv')
orig_s['coord_key'] = orig_s.apply(lambda r: (round(float(r['longitude']), 6), round(float(r['latitude']), 6)), axis=1)

# Filter
s_final = orig_s[orig_s['coord_key'].isin(s_coords_set)]
# Drop helper column
s_final = s_final.drop(columns=['coord_key'])

print(f" [OK] Healthy filtered: {s_final.point_id.nunique()} unique points found.")

print(" [INFO] Filtering Disturbed spectral data...")
orig_d = pd.read_csv('ndvi_evi_nbr_paramo_perdida_multitemporal.csv')
orig_d['coord_key'] = orig_d.apply(lambda r: (round(float(r['longitude']), 6), round(float(r['latitude']), 6)), axis=1)

d_final = orig_d[orig_d['coord_key'].isin(d_coords_set)]
d_final = d_final.drop(columns=['coord_key'])

print(f" [OK] Disturbed filtered: {d_final.point_id.nunique()} unique points found.")

# 3. Save new clean spectral datasets
s_final.to_csv('sano_spectral_clean.csv', index=False)
d_final.to_csv('perdida_spectral_clean.csv', index=False)

print("\n[SUCCESS] Clean spectral datasets generated:")
print(f" - sano_spectral_clean.csv ({os.path.getsize('sano_spectral_clean.csv')/1024/1024:.2f} MB)")
print(f" - perdida_spectral_clean.csv ({os.path.getsize('perdida_spectral_clean.csv')/1024/1024:.2f} MB)")
