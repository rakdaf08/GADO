"""Guard against lost manual work and misleading lexical/metric treatment."""
from pathlib import Path
import tempfile
import unittest

import pandas as pd
from src.task2_mt.analyze_errors import editable_csv, tokens, add_scores, b1_log_digest


class ErrorAnalysisTests(unittest.TestCase):
    def test_new_experiments_do_not_invalidate_b1_provenance(self):
        row={'exp_id':'B1','model':'model','lang':'jav','config':'test',
             'metric_name':'bleu','value':30.55,'seed':42}
        old=pd.DataFrame([row])
        expanded=pd.DataFrame([row,dict(row,exp_id='B2',value=29.25)])
        self.assertEqual(b1_log_digest(old),b1_log_digest(expanded))
        changed=pd.DataFrame([dict(row,value=31.25)])
        self.assertNotEqual(b1_log_digest(old),b1_log_digest(changed))

    def test_lexical_tokens_exclude_placeholders_urls_mentions_and_digits(self):
        self.assertEqual(tokens('Nama [USERNAME] [URL] https://x.test @orang #tag 123 AIR air-air'),
                         ['nama', 'air', 'air-air'])

    def test_human_work_survives_regeneration_and_reordering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ratings.csv'
            old = pd.DataFrame({'id': ['x', 'y'], 'score': ['5', '2'], 'prediction': ['old-x', 'old-y']})
            old.to_csv(path, index=False)
            new = pd.DataFrame({'id': ['y', 'x'], 'score': ['', ''], 'prediction': ['new-y', 'new-x']})
            editable_csv(new, path, ['id'], ['score'])
            saved = pd.read_csv(path, dtype=str).set_index('id')
            self.assertEqual(saved.loc['x', 'score'], '5')
            self.assertEqual(saved.loc['y', 'score'], '2')
            self.assertEqual(saved.loc['x', 'prediction'], 'new-x')
            with self.assertRaises(ValueError):
                editable_csv(new.head(1), path, ['id'], ['score'])

    def test_case_only_difference_is_not_translation_damage(self):
        data = pd.DataFrame({'prediction': ['wc bau'], 'ind_text': ['WC Bau'],
                             'tgt_text': ['WC Bau'], 'copy_prediction': ['WC Bau'],
                             'nllb_prediction': ['WC Bau']})
        result = add_scores(data, {'wc', 'bau'})
        self.assertEqual(result.iloc[0].indobart_chrfpp_lowercase, 100)
        self.assertLess(result.iloc[0].indobart_chrfpp, 100)
        self.assertTrue(result.iloc[0].model_normalized_reference)
        self.assertTrue(result.iloc[0].copy_normalized_reference)
        self.assertEqual(result.iloc[0].oov_tokens, 0)


if __name__ == '__main__':
    unittest.main()
