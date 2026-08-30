import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── CSV resolution: bundled data/ (deployed) OR project path (local dev) ──
_DEPLOY_DATA = os.path.join(BASE_DIR, 'data')

def _csv(filename):
    """Return path to a CSV — bundled data/ dir takes priority."""
    bundled = os.path.join(_DEPLOY_DATA, filename)
    if os.path.isfile(bundled):
        return bundled
    # Fall back to original project location
    return os.path.normpath(os.path.join(
        BASE_DIR, '..', '5_Evaluation_Annotated', 'outputs',
        'ML_una_ZQ_Z01_L01_majority_dashboard', filename
    ))

CSV_RANKINGS = _csv('final_rankings_with_labels_2.csv')
CSV_VIS_ID   = _csv('Query_task_vis_ID.csv')

# Methods displayed on the map (order matters for toggles)
METHODS = [
    'm1_clip',
    'm2_finetuned_clip',
    'b1_siglip',
    'm3_qwen_rerank',
    'placeseek_physical_affective_m5',
]

# ── Caches ────────────────────────────────────────────────────
_df_cache     = None
_vis_id_cache = None


def _get_df():
    global _df_cache
    if _df_cache is None:
        _df_cache = pd.read_csv(CSV_RANKINGS)
    return _df_cache


def _get_vis_map():
    """Returns dict: Query_ID → {vis_id, category, vis_query}"""
    global _vis_id_cache
    if _vis_id_cache is None:
        vdf = pd.read_csv(CSV_VIS_ID)
        _vis_id_cache = {
            str(row['Query_ID']): {
                'vis_id':    str(row['Vis_ID']),
                'category':  str(row['Category']),
                'vis_query': str(row['Query']),
            }
            for _, row in vdf.iterrows()
        }
    return _vis_id_cache


def _image_web_path(pano_id, yaw):
    """Return the static URL for a street-view image."""
    if not pano_id:
        return None
    filename = f"{pano_id}_{int(yaw):03d}.jpg"
    return f"/static/images/{filename}"


# ── Public API ────────────────────────────────────────────────

def list_queries():
    """Return ordered list of unique queries, enriched with Vis_ID and Category."""
    df      = _get_df()
    vis_map = _get_vis_map()
    rows = (
        df.groupby('query_id')[['query_text', 'query_type']]
        .first()
        .reset_index()
    )
    vis_order = {qid: i for i, qid in enumerate(vis_map.keys())}
    rows['_sort'] = rows['query_id'].map(lambda q: vis_order.get(q, 999))
    rows = rows.sort_values('_sort')

    return [
        {
            'id':         str(r['query_id']),
            'vis_id':     vis_map.get(str(r['query_id']), {}).get('vis_id',    str(r['query_id'])),
            'category':   vis_map.get(str(r['query_id']), {}).get('category',  ''),
            'vis_query':  vis_map.get(str(r['query_id']), {}).get('vis_query', ''),
            'query_type': str(r['query_type']) if pd.notna(r['query_type']) else '',
        }
        for _, r in rows.iterrows()
    ]


def load_query_geojson(query_id):
    """Return a GeoJSON FeatureCollection for one query."""
    df  = _get_df()
    sub = df[df['query_id'] == query_id]
    if sub.empty:
        return None

    first   = sub.iloc[0]
    vis_map = _get_vis_map()
    vis     = vis_map.get(query_id, {})

    def _str(val):
        return str(val) if pd.notna(val) else ''

    meta = {
        'type':                  'FeatureCollection',
        'query_id':              query_id,
        'vis_id':                vis.get('vis_id',    query_id),
        'category':              vis.get('category',  ''),
        'vis_query':             vis.get('vis_query', _str(first.get('query_text'))),
        'query_text':            _str(first.get('query_text')),
        'query_type':            _str(first.get('query_type')),
        'physical_target_text':  _str(first.get('physical_target_text')),
        'affective_target_text': _str(first.get('affective_target_text')),
    }

    features = []
    for _, row in sub.iterrows():
        try:
            lng = float(row['lng'])
            lat = float(row['lat'])
        except (KeyError, ValueError, TypeError):
            continue

        # Per-method rank + score
        methods_data = {}
        for method in METHODS:
            rank_col  = f'{method}_rank'
            score_col = f'{method}_score'
            if rank_col in sub.columns:
                rank_val = row.get(rank_col)
                if pd.notna(rank_val):
                    score_val = row.get(score_col)
                    methods_data[method] = {
                        'rank':  int(rank_val),
                        'score': round(float(score_val), 6) if pd.notna(score_val) else None,
                    }

        if not methods_data:
            continue

        # Resolve image URL
        pano_id  = _str(row.get('pano_id'))
        yaw_val  = row.get('yaw')
        web_path = _image_web_path(pano_id, yaw_val) if pd.notna(yaw_val) else None

        # Fallback: use /image proxy with raw local path
        if web_path is None:
            raw = row.get('image_path')
            if pd.notna(raw) and raw and os.path.isfile(str(raw)):
                web_path = f"/image?path={str(raw).replace(chr(92), '/')}"

        def _float(val):
            return round(float(val), 2) if pd.notna(val) else None

        features.append({
            'type': 'Feature',
            'geometry': {'type': 'Point', 'coordinates': [lng, lat]},
            'properties': {
                'record_id':       _str(row.get('dedupe_key')),
                'pano_id':         pano_id,
                'yaw':             int(yaw_val) if pd.notna(yaw_val) else None,
                'physical_match':  _float(row.get('physical_match')),
                'affective_match': _float(row.get('affective_match')),
                'overall_match':   _float(row.get('overall_match')),
                'num_annotators':  int(row['num_annotators']) if pd.notna(row.get('num_annotators')) else None,
                'image_path':      web_path,
                'methods':         methods_data,
            },
        })

    meta['features'] = features
    return meta
