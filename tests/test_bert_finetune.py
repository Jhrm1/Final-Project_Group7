import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]


def test_saved_bert_bundle_keeps_selected_threshold(tmp_path, monkeypatch):
    script = ROOT / "scripts" / "04_bert_finetune.py"
    spec = importlib.util.spec_from_file_location("bert_finetune", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "BEST_DIR", tmp_path)

    model = SimpleNamespace(
        bert=SimpleNamespace(save_pretrained=lambda path: None),
        classifier=SimpleNamespace(
            state_dict=lambda: {},
            in_features=4,
            out_features=2,
        ),
    )
    tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
    module.save_best_model(model, tokenizer, ["label_a", "label_b"], 0.27)

    config = json.loads((tmp_path / "inference_config.json").read_text())
    assert config["threshold"] == 0.27
    assert config["max_length"] == module.MAX_LEN
