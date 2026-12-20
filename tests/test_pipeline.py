"""Local checks with artificial data. No downloads, BERT weights or Wulver needed."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C
import evaluate as E
import provenance as P
import baselines as B
import run_model as R
import compare
import perturb
import make_figures


class PipelineTests(unittest.TestCase):
    def test_label_mapping(self):
        self.assertEqual(R.phishing_index({0: "BENIGN", 1: "PHISHING"}), 1)
        self.assertEqual(R.phishing_index({0: "PHISHING", 1: "NOT PHISHING"}), 0)
        self.assertEqual(R.phishing_index({0: "LABEL_0", 1: "LABEL_1"}), 1)
        with self.assertRaises(ValueError):
            R.phishing_index({0: "unknown", 1: "other"})

    def test_threshold_uses_validation_only(self):
        y = np.array([0, 0, 1, 1])
        val = np.array([0, 1, 4, 5])
        first, test = R.calibrated_rows(y, val, y, np.array([0, 1, 2, 3]))
        self.assertEqual(first["threshold"], 4)
        self.assertEqual(test["threshold"], 4)
        self.assertEqual(test["recall"], 0)
        _, changed_test = R.calibrated_rows(y, val, y[::-1], np.array([9, 8, 7, 6]))
        self.assertEqual(changed_test["threshold"], 4)

    def test_threshold_against_brute_force(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            y = np.r_[np.zeros(20, dtype=int), np.ones(20, dtype=int)]
            scores = rng.integers(0, 15, size=len(y))
            result = E.fpr_at_recall(y, scores)
            candidates = [E.rates(y, scores >= t)[1] for t in set(scores)
                          if E.rates(y, scores >= t)[0] >= 0.95]
            self.assertAlmostEqual(result["fpr"], min(candidates))

    def test_small_pipeline(self):
        # All messages, labels and model scores are artificial. They do not
        # represent actual phishing messages or a real BERT evaluation.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, results, fig = [root / n for n in ("data", "results", "fig")]
            for d in (data, results, fig):
                d.mkdir()
            source = root / "texts.json"
            messages = [
                {"text": ("alpha " if i % 2 else "beta ") +
                         "ordinary sample text " * 12 + f" item {i}", "label": i % 2}
                for i in range(200)
            ]
            source.write_text(json.dumps(messages + [messages[0],
                              {"text": "short sample", "label": 0}]))
            mock_hub = types.ModuleType("huggingface_hub")
            mock_hub.hf_hub_download = lambda *a, **k: str(source)

            with patch.multiple(C, DATA=data, RESULTS=results, FIG=fig, PERT_SAMPLE=4):
                with patch.dict(sys.modules, {"huggingface_hub": mock_hub}):
                    import prepare_data
                    with patch.object(sys, "argv", ["prepare_data.py"]):
                        prepare_data.main()
                info = P.read_json(results / "data_info.json")
                self.assertEqual(info["raw_count"], 202)
                self.assertEqual(info["after_filter"], 200)
                self.assertEqual(sum(x["n"] for x in info["splits"].values()), 200)
                P.check_splits({k:v["sha256"] for k,v in info["splits"].items()})
                original_tune = B.tune_keyword_size
                with patch.object(B, "tune_keyword_size",
                                  side_effect=lambda train, val: original_tune(
                                      train, val, grid=(1, 2), min_count=1)):
                    B.main()

                def fake_score(texts, return_prob=False, **kwargs):
                    # Deliberately make validation and test scores differ.
                    texts = list(texts)
                    offset = 4 if len(texts) == 30 and texts[0] == val_first else 2
                    score = np.array([offset if "alpha" in text else -1 for text in texts], float)
                    return (score, 1/(1+np.exp(-score))) if return_prob else score

                val_first = pd.read_csv(data / "val.csv")["text"].iloc[0]
                mock_state = {"revision":"synthetic-only", "id2label":{0:"BENIGN",1:"PHISHING"},
                              "phish_idx":1, "dev":"mock"}
                with patch.object(R, "load", return_value=mock_state), patch.object(R, "score", side_effect=fake_score):
                    R.main()
                    compare.main()
                    v = P.read_json(results / "bert_val.json")
                    t = P.read_json(results / "bert_test.json")
                    self.assertEqual(v["threshold"], 4)
                    self.assertEqual(t["threshold"], 4)
                    self.assertEqual(t["recall"], 0)
                    curve = pd.read_csv(results / "claim_table.csv").iloc[-1]
                    self.assertEqual(curve["threshold"], 2)
                    self.assertEqual(curve["recall"], 1)
                    frozen = pd.read_csv(results / "validation_threshold_test.csv").iloc[-1]
                    self.assertEqual(frozen["recall"], 0)
                    self.assertFalse(P.read_json(results / "verdict.json")
                                     ["validation_threshold_test"]["recall_target_met"]["bert"])

                    # The control reuses the original test scores and does not infer again.
                    expected_configs = [("none", 0)] + [(k, s)
                             for k in ("synonym", "obfuscate", "dropkw")
                             for s in C.PERT_STRENGTHS]
                    for k, s in expected_configs:
                        with patch.object(sys, "argv", ["perturb.py", "--kind", k,
                                                       "--strength", str(s)]):
                            perturb.main()
                        r = P.read_json(results / f"pert_{k}_{s:g}.json")
                        self.assertEqual(r["threshold_bert"], 4)
                        self.assertEqual(r["threshold_selected_on"], "val")
                        self.assertEqual(r["n"], 4)
                    self.assertEqual(P.read_json(results / "pert_none_0.json")["recall_bert"], 0)

                compare.load_runs()
                make_figures.fig1_headline()
                make_figures.fig2_tradeoff()
                make_figures.fig3_anchor()
                make_figures.fig4_perturbation()
                make_figures.fig5_frozen_thresholds()
                self.assertEqual(len(list(fig.glob("*.png"))), 5)

                # Detect a stale file instead of silently combining results from different runs.
                original = (data / "test.csv").read_bytes()
                (data / "test.csv").write_bytes(original + b"\n")
                with self.assertRaises(ValueError):
                    compare.load_runs()
                (data / "test.csv").write_bytes(original)
                original = (results / "scores_bert_test.npy").read_bytes()
                (results / "scores_bert_test.npy").write_bytes(original+b"\n")
                with self.assertRaises(ValueError):
                    compare.load_runs()

    def test_notebook_syntax_and_no_outputs(self):
        n = json.loads((Path(__file__).resolve().parents[1] /
                        "demo/phishing_triage_demo.ipynb").read_text())
        for c in n["cells"]:
            if c["cell_type"] == "code":
                compile("".join(c["source"]), "notebook", "exec")
                self.assertIsNone(c["execution_count"])
                self.assertEqual(c["outputs"], [])


if __name__ == "__main__":
    unittest.main()
