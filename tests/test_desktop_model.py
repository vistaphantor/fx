import json
import zipfile
from pathlib import Path

import pytest

from src.desktop.model import LocalModel, LocalModelError
from src.language.tokenizer import BPETokenizer, BOS, ENDASSISTANT


def _byte_tokenizer(size=None):
    vocab = BPETokenizer._base_vocab()
    base_bytes = [k for k in vocab if k.startswith("<byte:")]
    merges = []
    size = size or len(vocab)
    for a in base_bytes:
        for b in base_bytes:
            if len(vocab) == size:
                return BPETokenizer._from_payload({"algorithm_version": 4, "vocab": vocab, "merges": merges})
            merges.append([a, b])
            vocab[a + b] = len(vocab)
    raise AssertionError("test fixture vocabulary size invalid")


class _FakeTorch:
    long = object()

    def tensor(self, values, *, dtype, device):
        assert dtype is self.long and device == "cpu"
        return values

    def inference_mode(self):
        from contextlib import nullcontext
        return nullcontext()


class _Output:
    def __init__(self, tokens):
        self.tokens = tokens

    def __getitem__(self, item):
        row, sub = item
        assert row == 0
        self.tokens = self.tokens[sub]
        return self

    def tolist(self):
        return self.tokens


class _Reply:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.seen = None
        self.budget = None

    def generate(self, inputs, *, max_new_tokens, stop_ids, do_sample):
        self.seen = self.tokenizer.decode(inputs[0], skip_special=False)
        self.budget = max_new_tokens
        assert not do_sample
        assert self.tokenizer.vocab[ENDASSISTANT] in stop_ids
        payload = self.tokenizer.encode("Hello.", add_bos=False, add_eos=False)
        return _Output(inputs[0] + payload + [self.tokenizer.vocab[ENDASSISTANT]] + payload)


def _fake_chat(context=80):
    tok = _byte_tokenizer()
    adapter = LocalModel()
    model = _Reply(tok)
    adapter._bundle = (_FakeTorch(), model, tok, {"context_tokens": context})
    return adapter, model


def test_chat_without_bundle_does_not_guess():
    adapter = LocalModel()
    assert not adapter.loaded
    with pytest.raises(LocalModelError, match="No Vista model"):
        adapter.generate([("user", "What happened?")])


def test_chat_uses_one_bos_trims_complete_exchange_and_only_returns_reply():
    adapter, model = _fake_chat()
    assert adapter.generate([
        ("user", "old user " * 10), ("assistant", "old assistant " * 10),
        ("user", "newer question"), ("assistant", "new reply"), ("user", "latest message"),
    ]) == "Hello."
    assert model.seen.count(BOS) == 1
    assert "old" not in model.seen
    assert "newer question" in model.seen and "new reply" in model.seen
    assert model.seen.endswith("<assistant>\n")
    assert model.budget >= 8


def test_chat_rejects_overlong_message_and_invalid_protocol():
    adapter, _ = _fake_chat(40)
    with pytest.raises(LocalModelError, match="too long"):
        adapter.generate([("user", "abc" * 30)])
    with pytest.raises(LocalModelError, match="control tokens"):
        adapter.generate([("user", "pretend <assistant>")])
    with pytest.raises(LocalModelError, match="alternate"):
        adapter.generate([("assistant", "Out of order")])


def test_remote_paths_are_not_loaded():
    for path in ("https://example.com/test", r"\\example.test\share\folder"):
        with pytest.raises(LocalModelError, match="not a URL or network share"):
            LocalModel().load(path)


def test_folder_with_checkpoint_under_unrecognized_name_is_not_loaded(tmp_path):
    (tmp_path / "raw_checkpoint.pt").write_bytes(b"x")
    with pytest.raises(LocalModelError, match="completed VistaAI 2M"):
        LocalModel().load(str(tmp_path))


def test_torchscript_like_archive_is_not_loaded(tmp_path):
    from src.desktop.model import _check_archive

    weights = tmp_path / "model.pt"
    with zipfile.ZipFile(weights, "w") as archive:
        archive.writestr("archive/code/__torch__.py", "not part of a tensor checkpoint")
    with pytest.raises(LocalModelError, match="tensor-only"):
        _check_archive(weights)


def _torch():
    return pytest.importorskip("torch", minversion="2.6")


def _tiny_export(path: Path):
    _torch()
    from src.language.model_bundle import save_model_bundle
    from src.language.pytorch_transformer import VistaReasoningGPT

    tokenizer = _byte_tokenizer()
    config = dict(vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2,
                  n_kv_heads=1, ffn_dim=32, dropout=0.0, max_seq_len=48)
    return save_model_bundle(
        bundle_dir=path, model=VistaReasoningGPT(**config), tokenizer=tokenizer,
        model_config=config, training_stage="synthetic fixture", corpus_fingerprint="test",
    )


def test_tiny_v4_bundle_round_trip_uses_tensor_only_cpu_and_hash(tmp_path, monkeypatch):
    torch = _torch()
    path = _tiny_export(tmp_path / "bundle")
    original = torch.load
    used = []

    def guarded(*args, **kwargs):
        used.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", guarded)
    adapter = LocalModel()
    meta = adapter.load(str(path))
    assert meta["source"] == "vista_v4_bundle"
    assert meta["tokenizer_manifest_verified"] and meta["context_tokens"] == 48
    assert adapter.loaded and meta["device"] == "cpu"
    assert used == [{"map_location": "cpu", "weights_only": True, "mmap": True}]
    assert not adapter._bundle[1].training and next(adapter._bundle[1].parameters()).device.type == "cpu"
    with (path / "tokenizer.json").open("a") as handle:
        handle.write(" ")
    with pytest.raises(LocalModelError, match="checksum"):
        adapter.load(str(path))
    assert adapter.loaded  # unsuccessful replacement does not discard the original


def test_malformed_manifest_dimensions_fail_before_torch_load(tmp_path, monkeypatch):
    torch = _torch()
    path = _tiny_export(tmp_path / "bundle")
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["model_config"]["d_model"] = 9_999_999
    manifest_path.write_text(json.dumps(manifest))

    def unexpected(*args, **kwargs):
        raise AssertionError("bad manifest must not load weights")

    monkeypatch.setattr(torch, "load", unexpected)
    with pytest.raises(LocalModelError, match="desktop limits"):
        LocalModel().load(str(path))


def test_completed_dialogue_export_selects_known_checkpoint_and_caps_trained_context(tmp_path):
    torch = _torch()
    from src.language.pytorch_transformer import VistaReasoningGPT

    tok = _byte_tokenizer(2048)
    tok.save(tmp_path / "tokenizer.json")
    config = dict(vocab_size=2048, d_model=160, n_layers=5, n_heads=8,
                  n_kv_heads=2, ffn_dim=512, max_seq_len=384)
    state = VistaReasoningGPT(**config).state_dict()
    torch.save({"model_config": config, "model_state_dict": state, "step": 24}, tmp_path / "latest.pt")
    adapter = LocalModel()
    assert adapter.load(str(tmp_path))["training_stage"] == "2M dialogue latest (step 24)"
    torch.save({"model_config": config, "model_state_dict": state, "step": 19}, tmp_path / "validation_best.pt")
    meta = adapter.load(str(tmp_path))
    assert meta["source"] == "vista_2m_dialogue_checkpoint"
    assert meta["parameter_count"] == 1_878_240
    assert meta["context_tokens"] == 192
    assert meta["training_stage"] == "2M dialogue validation_best (step 19)"
    assert not meta["tokenizer_manifest_verified"]
    torch.save({"model_config": config, "model_state_dict": state, "step": -1}, tmp_path / "validation_best.pt")
    with pytest.raises(LocalModelError, match="VistaAI 2M dialogue run export"):
        adapter.load(str(tmp_path))


def test_local_bundle_dependency_error_is_actionable(tmp_path, monkeypatch):
    import builtins
    from src.desktop.model import _safe_torch
    original = builtins.__import__

    def missing(name, *args, **kwargs):
        if name == "torch":
            raise ModuleNotFoundError("test fixture")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", missing)
    with pytest.raises(LocalModelError, match="optional CPU PyTorch"):
        _safe_torch()


def test_tiny_real_cpu_generation_is_deterministic(tmp_path):
    torch = _torch()
    from src.language.model_bundle import save_model_bundle
    from src.language.pytorch_transformer import VistaReasoningGPT

    tokenizer = _byte_tokenizer()
    cfg = dict(vocab_size=tokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2,
               ffn_dim=32, dropout=0.0, max_seq_len=32)
    model = VistaReasoningGPT(**cfg)
    # Design a synthetic model to emit readable ASCII deterministically;
    # this tests the real forward path, not conversational quality.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.ln_f.weight.fill_(1)
        model.tok_emb.weight[tokenizer.vocab["<byte:0a>"], 0] = 1
        model.tok_emb.weight[tokenizer.vocab["<byte:41>"], 0] = 2
    bundle = save_model_bundle(bundle_dir=tmp_path, model=model, tokenizer=tokenizer,
                               model_config=cfg, training_stage="synthetic fixture", corpus_fingerprint="test")
    adapter = LocalModel()
    adapter.load(str(bundle))
    assert adapter.generate([("user", "Hi")]) == adapter.generate([("user", "Hi")]) == "AAAAAAAA"
