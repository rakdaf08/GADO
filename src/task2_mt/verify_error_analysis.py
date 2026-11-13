"""Verify analysis populations, provenance, metric spot checks, and review state."""
import json
import math

import numpy as np
import pandas as pd
from sacrebleu.metrics import CHRF

from src.common.training import write_json
from src.data.config import ROOT, CORE_LANGS, SEED
from src.task2_mt.analyze_errors import RESULTS, read, sha256, CATEGORIES, b1_log_digest


def main():
    manifest = json.loads((RESULTS / 'task2_error_analysis_manifest.json').read_text())
    if manifest.get('b1_log_sha256') != b1_log_digest():
        raise ValueError('B1 result reference changed; rerun analysis')
    for relative, expected in manifest['input_sha256'].items():
        if sha256(ROOT / relative) != expected:
            raise ValueError(f'Analysis input changed: {relative}; rerun analysis')
    data = read(RESULTS / 'task2_sentence_analysis.csv')
    if len(data) != 6000 or data.duplicated(['lang', 'id']).any():
        raise ValueError('Wrong analysis population')
    numeric = pd.read_csv(RESULTS / 'task2_sentence_analysis.csv')
    for lang in CORE_LANGS:
        rows = data[data.lang == lang]
        source = read(RESULTS / f'task2_preds/B1-indobart-multi-indobart-multi-nusawrites-test-beam5/{lang}-details.csv')
        pd.testing.assert_frame_equal(rows[['id', 'tgt_text', 'ind_text', 'prediction']].reset_index(drop=True), source)
    for row in numeric.sample(18, random_state=SEED).itertuples():
        for prefix, hyp in [('indobart', row.prediction), ('nllb', row.nllb_prediction), ('copy', row.copy_prediction)]:
            for lowercase, suffix in [(False, ''), (True, '_lowercase')]:
                actual = CHRF(word_order=2, lowercase=lowercase).sentence_score(hyp, [row.ind_text]).score
                if not math.isclose(actual, getattr(row, f'{prefix}_chrfpp{suffix}'), abs_tol=1e-8):
                    raise ValueError('Sentence metric mismatch')
    bins = pd.read_csv(RESULTS / 'task2_length_quality.csv')
    if bins.groupby('lang')['count'].sum().to_dict() != dict.fromkeys(CORE_LANGS, 2000):
        raise ValueError('Length bins do not cover test population')
    summary = pd.read_csv(RESULTS / 'task2_error_summary.csv').set_index('lang')
    for lang, group in numeric.groupby('lang'):
        observed = summary.loc[lang]
        if observed.output_tokens != group.output_tokens.sum() or observed.oov_tokens != group.oov_tokens.sum():
            raise ValueError('OOV numerator/denominator mismatch')
        if not math.isclose(observed.oov_token_percent, 100 * group.oov_tokens.sum() / group.output_tokens.sum(), abs_tol=1e-8):
            raise ValueError('OOV rate mismatch')
    taxonomy = read(RESULTS / 'task2_error_taxonomy.csv')
    expected = numeric.sort_values(['indobart_chrfpp', 'lang', 'id'], kind='stable').head(50)
    if taxonomy[['lang', 'id']].values.tolist() != expected[['lang', 'id']].values.tolist():
        raise ValueError('Worst-50 selection mismatch')
    if not set(taxonomy.suggested_category) <= set(CATEGORIES) | {''}:
        raise ValueError('Unknown suggested category')
    if not set(taxonomy.manual_category) <= set(CATEGORIES) | {''}:
        raise ValueError('Unknown manual category')
    sample = read(RESULTS / 'task2_human_eval/samples.csv')
    if sample.groupby('lang').size().to_dict() != dict.fromkeys(CORE_LANGS, 50) or sample.sample_id.duplicated().any():
        raise ValueError('Human sample population mismatch')
    population = sorted(data[data.lang == CORE_LANGS[0]].id)
    expected_ids = np.random.default_rng(SEED).choice(population, size=50, replace=False).tolist()
    for lang in CORE_LANGS:
        selected = sample[sample.lang == lang]
        if selected.id.tolist() != expected_ids:
            raise ValueError('Human sample not reproducible from seed')
        expected_rows = data[data.lang == lang].set_index('id').loc[expected_ids].reset_index()
        pd.testing.assert_frame_equal(selected[['lang', 'id', 'tgt_text', 'ind_text', 'prediction']].reset_index(drop=True),
                                      expected_rows[['lang', 'id', 'tgt_text', 'ind_text', 'prediction']])
    if (sample.groupby('id').ind_text.nunique() != 1).any():
        raise ValueError('Paired content references differ across languages')
    filled = 0
    for rater in 'ABC':
        sheet = read(RESULTS / f'task2_human_eval/ratings_{rater}.csv')
        pd.testing.assert_frame_equal(sheet[sample.columns], sample)
        if set(sheet.rater) != {rater}:
            raise ValueError('Wrong rater identity')
        for field in ['adequacy_1_5', 'fluency_1_5']:
            values = sheet.loc[sheet[field] != '', field]
            if not values.isin(['1', '2', '3', '4', '5']).all():
                raise ValueError(f'Invalid human scores in {rater}/{field}')
            filled += len(values)
    receipt = {'verified': True, 'sentences': 6000, 'metric_spot_checks': 108,
               'worst_cases': len(taxonomy), 'ai_suggestions': int(taxonomy.suggested_category.ne('').sum()),
               'manually_categorized': int(taxonomy.manual_category.ne('').sum()),
               'human_samples': len(sample), 'raters': 3, 'filled_human_scores': filled,
               'manual_work_remaining': bool(taxonomy.manual_category.eq('').any() or filled < 900)}
    write_json(RESULTS / 'task2_error_analysis_verification.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
