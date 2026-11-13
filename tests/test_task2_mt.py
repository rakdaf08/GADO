"""Leakage guards and offline train/inference compatibility checks.

Run: python -m unittest discover -s tests -p test_task2_mt.py
For real-tokenizer integration, set GADO_TEST_TOKENIZER to a local tokenizer
directory (never downloads from inside a test).
"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from src.task2_mt.prepare_data import load_splits


class SplitGuards(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.holdout = self.root / "holdout.txt"
        self.holdout.write_text("sentiment-held-out\n", encoding="utf-8")
        for lang in ("jav", "sun"):
            for split, size in (("train", 8), ("valid", 2), ("test", 2)):
                pd.DataFrame({"id": [f"{split}-{i}" for i in range(size)],
                              "tgt_text": [f"{lang} teks {i}" for i in range(size)],
                              "ind_text": [f"teks {i}" for i in range(size)]}).to_csv(self.root / f"{lang}-{split}.csv", index=False)

    def load(self, **kwargs):
        return load_splits(["jav", "sun"], self.root, self.holdout, **kwargs)

    def edit(self, lang, split, column, value):
        path = self.root / f"{lang}-{split}.csv"
        df = pd.read_csv(path)
        df.loc[0, column] = value
        df.to_csv(path, index=False)

    def test_nested_subsets_keep_validation_and_test_unchanged(self):
        small, _ = self.load(train_fraction=.25)
        medium, _ = self.load(train_fraction=.5)
        full, _ = self.load()
        for lang in ("jav", "sun"):
            a, b, c = (set(d["train"].loc[d["train"].lang.eq(lang), "id"]) for d in (small, medium, full))
            self.assertLess(a, b)
            self.assertLess(b, c)
        pd.testing.assert_frame_equal(small["valid"], full["valid"])
        pd.testing.assert_frame_equal(small["test"], full["test"])

    def test_holdout_leak_rejected_even_for_small_fraction(self):
        self.edit("jav", "train", "id", "sentiment-held-out")
        with self.assertRaisesRegex(ValueError, "holdout"):
            self.load(train_fraction=.01)

    def test_cross_language_overlap_rejected(self):
        self.edit("sun", "valid", "id", "train-0")
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.load()

    def test_duplicate_id_rejected(self):
        self.edit("jav", "train", "id", "train-1")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.load()

    def test_empty_target_rejected(self):
        self.edit("jav", "train", "ind_text", "   ")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.load()

    def test_missing_holdout_rejected(self):
        self.holdout.unlink()
        with self.assertRaises(FileNotFoundError):
            self.load()


class EvaluationFiles(unittest.TestCase):
    def test_finished_smoke_does_not_block_first_full_run(self):
        from src.task2_mt.train import check_output_directory
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "smoke").mkdir()
            (root / "smoke" / "run_config.json").write_text("{}")
            check_output_directory(root)
            (root / "run_config.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                check_output_directory(root)

    def test_multiple_beams_keep_separate_predictions(self):
        from src.task2_mt import evaluate
        from src.common import results
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with patch.object(evaluate, "RESULTS", root), patch.object(evaluate, "PREDS", root / "preds"), patch.object(results, "RESULTS", root):
                for beam, hyp in ((1, "satu contoh kalimat indonesia"), (5, "dua contoh kalimat indonesia")):
                    evaluate.evaluate_and_log("B4", "testmodel", "jav", f"test-beam{beam}", [hyp],
                                              ["satu contoh kalimat indonesia"], qualified_path=True)
                files = list((root / "preds").glob("*/*.txt"))
                self.assertEqual(len(files), 2)
                self.assertNotEqual(files[0].read_text(), files[1].read_text())
                self.assertEqual(len(pd.read_csv(root / "task2_results.csv")), 4)

    def test_metrics_reject_mismatched_lengths(self):
        from src.task2_mt.evaluate import score
        with self.assertRaises(ValueError):
            score(["one"], ["one", "two"])


class RunAudit(unittest.TestCase):
    def setUp(self):
        from src.task2_mt.evaluate import score
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pred = self.root / "preds"
        self.pred.mkdir()
        (self.root / "run_config.json").write_text(json.dumps({"langs": ["jav"], "train_fraction": 1.0, "smoke_test": False}))
        (self.root / "training_history.json").write_text(json.dumps([
            {"epoch": 1, "step": 10, "eval_chrf": 42.0}, {"epoch": 2, "step": 20, "eval_chrf": 41.0}]))
        (self.root / "selection.json").write_text(json.dumps({"best_metric": 42.0, "best_checkpoint": "checkpoint-10"}))
        self.frame = pd.DataFrame({"id": ["a", "b"], "lang": ["jav", "jav"],
            "source": ["iki conto", "iku conto"], "target": ["ini satu contoh kalimat", "itu dua contoh kalimat"]})
        detail = self.frame.rename(columns={"source": "tgt_text", "target": "ind_text"}).drop(columns="lang")
        detail["prediction"] = detail.ind_text
        detail.to_csv(self.pred / "jav-details.csv", index=False)
        (self.pred / "indobart-multi-jav.txt").write_text("\n".join(detail.prediction) + "\n", encoding="utf-8")
        metrics, sigs = score(detail.prediction.tolist(), detail.ind_text.tolist())
        (self.pred / "jav-evaluation.json").write_text(json.dumps({"count": 2, "metrics": metrics, "signatures": sigs,
            "dataset": "nusawrites", "split": "test", "beam": 5}))
        self.log = self.root / "results.csv"
        pd.DataFrame([{"lang": "jav", "model": "indobart-multi", "metric_name": name,
            "config": "nusawrites-test-beam5", "value": round(value, 4)} for name, value in metrics.items()]).to_csv(self.log, index=False)
        patcher = patch("src.task2_mt.verify_run.load_splits", return_value=({"test": self.frame}, {}))
        patcher.start()
        self.addCleanup(patcher.stop)

    def verify(self):
        from src.task2_mt.verify_run import verify
        return verify(self.root, self.pred, self.log)

    def test_recomputed_metrics_and_checkpoint_match(self):
        audit = self.verify()
        self.assertTrue(audit["verified"])
        self.assertEqual(audit["best_epoch"], 1)

    def test_reordered_ids_rejected(self):
        p = self.pred / "jav-details.csv"
        d = pd.read_csv(p)
        d["id"] = ["b", "a"]
        d.to_csv(p, index=False)
        with self.assertRaisesRegex(ValueError, "not aligned"):
            self.verify()

    def test_wrong_checkpoint_step_rejected(self):
        (self.root / "selection.json").write_text(json.dumps({"best_metric": 42.0, "best_checkpoint": "checkpoint-20"}))
        with self.assertRaisesRegex(ValueError, "checkpoint step"):
            self.verify()

    def test_modified_result_log_rejected(self):
        d = pd.read_csv(self.log)
        d.loc[0, "value"] = 0
        d.to_csv(self.log, index=False)
        with self.assertRaisesRegex(ValueError, "result log mismatch"):
            self.verify()

    def test_mismatched_prediction_text_rejected(self):
        (self.pred / "indobart-multi-jav.txt").write_text("wrong prediction\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "prediction text file"):
            self.verify()


@unittest.skipUnless(os.environ.get("GADO_TEST_TOKENIZER"), "Set GADO_TEST_TOKENIZER for offline real-tokenizer integration")
class TokenizerIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("USE_TF", "0")
        from src.task2_mt.indobart import load_tokenizer
        cls.tokenizer = load_tokenizer(os.environ["GADO_TEST_TOKENIZER"], local_files_only=True)

    def test_native_ids_match_reference_toolkit(self):
        from src.task2_mt.indobart import encode_source, encode_target
        fixtures = json.loads((Path(__file__).parent / "fixtures/indobart-tokenizer.json").read_text(encoding="utf-8"))
        for row in fixtures:
            self.assertEqual(self.tokenizer.encode(row["text"], add_special_tokens=False), row["plain_ids"])
            self.assertEqual(encode_target(self.tokenizer, row["text"], 128), row["target"])
            for lang in ("jav", "sun", "min"):
                self.assertEqual(encode_source(self.tokenizer, row["text"], lang, 128), row["source"][lang])

    def test_truncation_preserves_language_and_eos(self):
        from src.task2_mt.indobart import encode_source
        for lang, token in (("jav", 40000), ("sun", 40001), ("min", 40004)):
            ids = encode_source(self.tokenizer, "rumah " * 100, lang, 8)
            self.assertEqual(len(ids), 8)
            self.assertEqual(ids[0], 0)
            self.assertEqual(ids[-2:], [2, token])

    def test_padding_masks_loss_and_shifts_decoder(self):
        from src.task2_mt.indobart import PairDataset, MTCollator
        frame = pd.DataFrame([{"source": "rumah", "target": "rumah", "lang": "min"},
                              {"source": "rumah sangat bagus", "target": "rumah sangat bagus", "lang": "jav"}])
        data = PairDataset(frame, self.tokenizer, 16)
        batch = MTCollator(self.tokenizer)([data[0], data[1]])
        self.assertEqual(batch["decoder_input_ids"][0, 0].item(), 40002)
        self.assertEqual(batch["labels"][0, -1].item(), -100)
        self.assertEqual(batch["decoder_attention_mask"][0, -1].item(), 0)
        self.assertEqual(batch["input_ids"][0, -1].item(), 1)
        self.assertEqual(batch["decoder_input_ids"][0, 1].item(), batch["labels"][0, 0].item())

    def test_save_reload_preserves_model_outputs_and_minang_id(self):
        import torch
        from transformers import MBartConfig, MBartForConditionalGeneration
        from src.task2_mt.indobart import configure_model, generate_texts
        from src.task2_mt.predict import load_translator
        torch.set_num_threads(2)
        model = MBartForConditionalGeneration(MBartConfig(vocab_size=len(self.tokenizer), d_model=16,
                    encoder_layers=1, decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
                    encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=32,
                    pad_token_id=1, bos_token_id=0, eos_token_id=2))
        configure_model(model, self.tokenizer, beam=1, max_length=8)
        before = generate_texts(["rumah gadang"], "min", self.tokenizer, model, beam=1, max_length=8)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model.save_pretrained(root)
            self.tokenizer.save_pretrained(root)
            (root / "run_config.json").write_text(json.dumps({"langs": ["jav", "sun", "min"], "beam": 1, "max_length": 8}), encoding="utf-8")
            loaded, tok, _ = load_translator(root, "cpu")
            self.assertEqual(tok.convert_tokens_to_ids("[minangkabau]"), 40004)
            after = generate_texts(["rumah gadang"], "min", tok, loaded, beam=1, max_length=8)
            self.assertEqual(before, after)
            load_translator.cache_clear()


if __name__ == "__main__":
    unittest.main()
