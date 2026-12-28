"""Separate renderer/acoustic lineage, PCM uniqueness and speaker proof."""
import re
HEX=re.compile(r'^[0-9a-f]{64}$')

def paired_identity(a,b,require_distinct_root=True):
    for row in (a,b):
        if row.get('partition')!='dev' or not row.get('path') or not HEX.fullmatch(str(row.get('pcm_sha',''))) or not HEX.fullmatch(str(row.get('model_sha',''))) or not row.get('root') or not row.get('dataset') or not row.get('speaker_id'):raise ValueError('missing pair provenance')
    if a['path']!=b['path']:raise ValueError('path mismatch')
    if a['pcm_sha']==b['pcm_sha']:raise ValueError('duplicate PCM')
    root_distinct=a['root']!=b['root'] and a['model_sha']!=b['model_sha']
    if require_distinct_root and not root_distinct:raise ValueError('not an independent renderer root')
    # Different source datasets do not prove different underlying persons.
    speaker_status=('MATCHED_DATASET_ID' if a['speaker_id']==b['speaker_id']else 'DISTINCT_DATASET_ID') if a['dataset']==b['dataset'] else 'CROSS_DATASET_IDENTITY_UNVERIFIED'
    return dict(root_distinct=root_distinct,speaker_status=speaker_status)
