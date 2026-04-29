import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN

# Mock data
data = {
    'point_id': range(100),
    'latitude': np.random.normal(0, 0.1, 100).tolist() + [10, 11], # 2 outliers
    'longitude': np.random.normal(0, 0.1, 100).tolist() + [10, 11]
}
df = pd.DataFrame(data)

def test_filter(df):
    pts = df[['point_id', 'latitude', 'longitude']].drop_duplicates()
    coords = pts[['latitude', 'longitude']].values
    db = DBSCAN(eps=0.018, min_samples=3).fit(coords)
    pts['cluster'] = db.labels_
    outliers = pts[pts['cluster'] == -1]['point_id'].values
    print(f"Outliers detected: {len(outliers)}")
    return df[~df['point_id'].isin(outliers)]

clean_df = test_filter(df)
print(f"Remaining rows: {len(clean_df)}")
