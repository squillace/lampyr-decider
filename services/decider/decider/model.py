"""ONNX Runtime NLI cross-encoder used as the decision backend (CPU only, single-threaded)."""

import json
import math
import os
from pathlib import Path

from .api import ScoreResult

DEFAULT_MODEL_DIR = "/models/decider"


class OnnxNLI:
    """Scores (premise, hypothesis) pairs and returns entailment logits and probabilities.

    Works with 2-class (entailment / not_entailment) and 3-class (entailment / neutral / contradiction)
    sequence-classification exports; the label order is read from config.json.
    """

    def __init__(self, model_dir: str, max_length: int = 512, batch_size: int = 16):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        directory = Path(model_dir)
        config = json.loads((directory / "config.json").read_text())
        manifest_path = directory / "manifest.json"
        self.manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        self.name = os.environ.get("DECIDER_MODEL_NAME") or self.manifest.get("repo", "decider")

        labels = {int(k): str(v).lower() for k, v in config["id2label"].items()}
        entail = [i for i, label in labels.items() if label == "entailment"]
        against = [i for i, label in labels.items() if label in ("contradiction", "not_entailment")]
        if len(entail) != 1 or len(against) != 1:
            raise RuntimeError(f"unsupported NLI labels in config.json: {labels}")
        self.entail_index, self.against_index = entail[0], against[0]
        self.labels = labels

        self.max_length = max_length
        self.batch_size = batch_size
        tokenizer_file = str(directory / "tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tokenizer_file)
        self.tokenizer.enable_truncation(max_length=max_length, strategy="only_first")
        pad_id = next((i for i in (self.tokenizer.token_to_id(t) for t in ("[PAD]", "<pad>")) if i is not None), 0)
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token=self.tokenizer.id_to_token(pad_id) or "[PAD]")
        self.counter = Tokenizer.from_file(tokenizer_file)  # no truncation or padding: used for accounting
        self.counter.no_truncation()
        self.counter.no_padding()

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(directory / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

    def count_tokens(self, text: str) -> int:
        return len(self.counter.encode(text, add_special_tokens=False).ids)

    def score(self, premise: str, hypotheses: list[str]) -> ScoreResult:
        np = self._np
        premise_tokens = self.count_tokens(premise)
        entail_logits: list[float] = []
        entail_probs: list[float] = []
        used = 0
        truncated = False
        for start in range(0, len(hypotheses), self.batch_size):
            chunk = hypotheses[start:start + self.batch_size]
            encodings = self.tokenizer.encode_batch([(premise, h) for h in chunk])
            feeds = {}
            if "input_ids" in self.input_names:
                feeds["input_ids"] = np.array([e.ids for e in encodings], dtype=np.int64)
            if "attention_mask" in self.input_names:
                feeds["attention_mask"] = np.array([e.attention_mask for e in encodings], dtype=np.int64)
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in encodings], dtype=np.int64)
            logits = self.session.run(None, feeds)[0]
            for encoding, row in zip(encodings, logits):
                yes, no = float(row[self.entail_index]), float(row[self.against_index])
                top = max(yes, no)
                entail_logits.append(yes)
                entail_probs.append(math.exp(yes - top) / (math.exp(yes - top) + math.exp(no - top)))
                used += int(sum(encoding.attention_mask))
                if encoding.overflowing:
                    truncated = True
        # A premise longer than the window is truncated (only_first); report it instead of hiding it.
        if premise_tokens + 8 > self.max_length:
            truncated = True
        return ScoreResult(entail_logits, entail_probs, used, truncated)


_model = None


def load_model() -> OnnxNLI:
    """Load once per process (per fiber). Called lazily on the first request; see docs/design.md."""
    global _model
    if _model is None:
        _model = OnnxNLI(
            os.environ.get("DECIDER_MODEL_DIR", DEFAULT_MODEL_DIR),
            max_length=int(os.environ.get("DECIDER_MAX_LENGTH", "512")),
            batch_size=int(os.environ.get("DECIDER_BATCH_SIZE", "16")),
        )
    return _model


def loaded() -> bool:
    return _model is not None
