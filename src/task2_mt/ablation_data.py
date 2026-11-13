"""Explicit B5-only data regime. The normal clean-split guard is unchanged."""
import hashlib
from pathlib import Path

from src.data.config import PROCESSED, SEED, nusawrites_path
from src.task2_mt.prepare_data import load_splits, read_pairs


def load_ablation_splits(langs, train_fraction=1.0, seed=SEED,
                         data_dir=PROCESSED / 'mt', holdout_path=PROCESSED / 'holdout_ids.txt',
                         raw_path=nusawrites_path):
    if train_fraction != 1.0:
        raise ValueError('B5 leaky regime requires the full raw training set')
    frames, report = load_splits(langs, data_dir, holdout_path, train_fraction, seed)
    holdout = set(Path(holdout_path).read_text(encoding='utf-8').splitlines())
    contaminated = []
    records = []
    for lang in langs:
        path = raw_path('mt', lang, 'train')
        raw = read_pairs(path)
        clean = read_pairs(data_dir / f'{lang}-train.csv')
        nonholdout = raw[~raw.id.isin(holdout)]
        if nonholdout.sort_values('id').reset_index(drop=True).to_dict('list') != clean.sort_values('id').reset_index(drop=True).to_dict('list'):
            raise ValueError(f'{lang}: raw minus holdout does not equal the verified clean train')
        leaked = sorted(set(raw.id) & holdout)
        if not leaked:
            raise ValueError(f'{lang}: B5 must contain an actual sentiment holdout overlap')
        reserved = set(frames['valid'].id) | set(frames['test'].id)
        if set(raw.id) & reserved:
            raise ValueError('B5 must not overlap MT valid/test; only sentiment holdout is exposed')
        sampled = raw.sample(frac=1, random_state=seed)
        contaminated.append(sampled.rename(columns={'tgt_text':'source', 'ind_text':'target'}).assign(lang=lang)[['id','lang','source','target']])
        records.append({'lang':lang, 'path':str(path), 'raw_train_rows':len(raw), 'clean_train_rows':len(clean),
                        'sentiment_holdout_overlap':len(leaked), 'exposed_ids':leaked,
                        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'text_sha256':hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()})
    import pandas as pd
    frames['train'] = pd.concat(contaminated, ignore_index=True)
    report.update(data_regime='b5-leaky', contamination=records,
                  warning='EXPERIMENTAL: sentiment holdout exposed in train; never use for demo/E2E production')
    return frames, report
