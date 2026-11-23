import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import nbformat
import pandas as pd

from src.task2_mt.ablation_data import load_ablation_splits
from src.task2_mt.prepare_data import load_splits
from src.task2_mt.train import parse_args


class AblationGuards(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.holdout=self.root/'holdout.txt'
        self.holdout.write_text('held\nmt-test\n')
        for split,ids in [('train',['a','b']),('valid',['mt-valid']),('test',['mt-test'])]:
            self.write(self.root/f'jav-{split}.csv',ids)
        self.raw=self.root/'raw.csv'; self.write(self.raw,['a','b','held'])

    def write(self,path,ids):
        pd.DataFrame({'id':ids,'tgt_text':['source '+i for i in ids],
                      'ind_text':['target '+i for i in ids]}).to_csv(path,index=False)

    def load(self):
        return load_ablation_splits(['jav'],data_dir=self.root,holdout_path=self.holdout,raw_path=lambda *_:self.raw)

    def test_b5_reintroduces_only_expected_holdout_rows(self):
        frames,report=self.load()
        self.assertEqual(set(frames['train'].id),{'a','b','held'})
        self.assertEqual(report['contamination'][0]['sentiment_holdout_overlap'],1)
        clean,_=load_splits(['jav'],self.root,self.holdout)
        self.assertEqual(set(clean['train'].id),{'a','b'})

    def test_raw_modifications_are_not_silently_accepted(self):
        self.write(self.raw,['a','b','held','unexpected'])
        with self.assertRaisesRegex(ValueError,'does not equal'):
            self.load()

    def test_text_hash_survives_windows_linux_newlines(self):
        path=self.root/'jav-train.csv'
        path.write_bytes(path.read_bytes().replace(b'\r\n',b'\n'))
        _,linux=load_splits(['jav'],self.root,self.holdout)
        path.write_bytes(path.read_bytes().replace(b'\n',b'\r\n'))
        _,windows=load_splits(['jav'],self.root,self.holdout)
        a,b=linux['files'][0],windows['files'][0]
        self.assertNotEqual(a['sha256'],b['sha256'])
        self.assertEqual(a['text_sha256'],b['text_sha256'])

    def test_b5_cannot_expose_mt_test(self):
        self.write(self.raw,['a','b','held','mt-test'])
        with self.assertRaisesRegex(ValueError,'must not overlap MT'):
            self.load()

    def test_default_model_directory_cannot_hold_b5_weights(self):
        with self.assertRaises(SystemExit):
            parse_args(['--data-regime','b5-leaky'])

    def test_demo_rejects_leaky_model(self):
        from src.task2_mt.predict import translate
        with patch('src.task2_mt.predict.load_translator',return_value=(None,None,{'data_regime':'b5-leaky'})):
            with self.assertRaisesRegex(ValueError,'cannot be used for demo'):
                translate('kalimat','jav')

    def test_notebook_embedded_reference_executes_as_python(self):
        repo=Path(__file__).resolve().parents[1]
        for name in ['08_mt_training_data_size_ablation','09_mt_per_language_models','11_mt_b5_training_data_variant']:
            book=nbformat.read(repo/f'notebooks/{name}.ipynb',as_version=4)
            cell=next(c.source for c in book.cells if c.cell_type=='code' and 'REFERENCE=' in c.source)
            tree=ast.parse(cell)
            reference=next(node for node in tree.body if isinstance(node,ast.Assign) and
                           any(isinstance(t,ast.Name) and t.id=='REFERENCE' for t in node.targets))
            namespace={'json':json}
            exec(compile(ast.Module(body=[reference],type_ignores=[]),'<reference>','exec'),namespace)
            self.assertEqual(namespace['REFERENCE']['run_config']['seed'],42)
            self.assertTrue(namespace['REFERENCE']['run_config']['gradient_checkpointing'])


if __name__=='__main__': unittest.main()
