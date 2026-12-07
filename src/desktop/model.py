"""Optional CPU-only chat with a trusted, local Vista model bundle.

This path deliberately does not call the legacy bundle loader, which accepts
pickled training artifacts. No hosted models, downloads, credentials, tools,
or broker execution are part of this adapter.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from pathlib import Path
from pickle import UnpicklingError
from threading import RLock


class LocalModelError(RuntimeError):
    """A safe, user-facing model or conversation error."""


_MAX_PARAMS = 450_000_000
_MAX_WEIGHTS_BYTES = 1_900_000_000
_MAX_TOKENIZER_BYTES = 8 * 1024 * 1024
_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_TURNS = 25
_MAX_TURN_CHARS = 4_000
_MAX_ANSWER_TOKENS = 96
_MIN_ANSWER_TOKENS = 8

# These are the local VistaReasoningGPT constructor's defaults, not values
# supplied by or imported from the model bundle.
_CONFIG_DEFAULTS = {
    "vocab_size": 8192, "d_model": 512, "n_layers": 16, "n_heads": 16,
    "n_kv_heads": None, "ffn_dim": 2048, "max_seq_len": 512,
    "dropout": 0.1, "rope_theta": 10_000.0, "ffn_type": "dense",
    "num_experts": 1, "experts_per_token": 1, "moe_ffn_dim": None,
    "shared_expert_ffn_dim": 0, "router_aux_loss_coef": 0.01, "router_jitter": 0.01,
}
_ZIP_RECORDS = {
    "data.pkl", ".format_version", ".storage_alignment", "byteorder",
    "version", ".data/serialization_id",
}


def _bundle_files(path: str) -> tuple[Path | None, Path, Path]:
    invalid_path = (
        not isinstance(path, str) or not path.strip()
        or path.startswith(("//", "\\\\")) or "://" in path
        or "\x00" in path
    )
    if invalid_path:
        raise LocalModelError("Choose a local Vista model bundle folder, not a URL or network share.")
    try:
        base = Path(path).expanduser()
        if base.is_symlink() or not base.is_dir():
            raise LocalModelError("Choose an existing local bundle folder, not a checkpoint file.")
        base = base.resolve(strict=True)
        def checked(name: str, limit: int) -> Path:
            file = base / name
            if file.is_symlink() or not file.is_file() or file.resolve(strict=True).parent != base:
                raise LocalModelError(f"Model file {name} is missing or is not a regular local file.")
            if not 0 < file.stat().st_size <= limit:
                raise LocalModelError(f"Model file {name} is empty or exceeds the desktop size limit.")
            return file

        manifest_file = base / "manifest.json"
        if manifest_file.exists() or manifest_file.is_symlink():
            return (checked("manifest.json", _MAX_MANIFEST_BYTES),
                    checked("tokenizer.json", _MAX_TOKENIZER_BYTES), checked("model.pt", _MAX_WEIGHTS_BYTES))
        for filename in ("validation_best.pt", "latest.pt"):
            file = base / filename
            if file.exists() or file.is_symlink():
                return (None, checked("tokenizer.json", _MAX_TOKENIZER_BYTES), checked(filename, 30_000_000))
        raise LocalModelError("Choose an exported Vista v4 bundle folder or a completed VistaAI 2M "
                              "dialogue output folder containing tokenizer.json and validation_best.pt or latest.pt.")
    except (OSError, RuntimeError, ValueError) as exc:
        if isinstance(exc, LocalModelError):
            raise
        raise LocalModelError("The model bundle folder could not be opened.") from exc


def _json(raw: bytes, name: str) -> dict:
    try:
        result = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise LocalModelError(f"Bundle {name} is not valid JSON.") from exc
    if not isinstance(result, dict):
        raise LocalModelError(f"Bundle {name} is not a JSON object.")
    return result


def _integer(value, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise LocalModelError("Bundle model dimensions exceed desktop limits or are malformed.")
    return value


def _config_sizes(settings: dict) -> tuple[int, int]:
    if not isinstance(settings, dict) or set(settings) - set(_CONFIG_DEFAULTS):
        raise LocalModelError("Bundle contains an unsupported model configuration.")
    c = _CONFIG_DEFAULTS | settings
    vocab = _integer(c["vocab_size"], 256, 65_536)
    d = _integer(c["d_model"], 8, 2048)
    layers = _integer(c["n_layers"], 1, 48)
    heads = _integer(c["n_heads"], 1, 32)
    kv_heads = heads if c["n_kv_heads"] is None else _integer(c["n_kv_heads"], 1, heads)
    seq = _integer(c["max_seq_len"], 16, 4096)
    ffn = _integer(c["ffn_dim"], 1, 8192)
    expert_ffn = ffn if c["moe_ffn_dim"] is None else _integer(c["moe_ffn_dim"], 1, 8192)
    shared = _integer(c["shared_expert_ffn_dim"], 0, 8192)
    num_experts = _integer(c["num_experts"], 1, 16)
    selected = _integer(c["experts_per_token"], 1, num_experts)
    for key, low, high in (("dropout", 0, 1), ("rope_theta", 1, 1_000_000),
                           ("router_aux_loss_coef", 0, 10), ("router_jitter", 0, 1)):
        val = c[key]
        if type(val) not in (int, float) or not low <= val <= high:
            raise LocalModelError(f"Bundle contains an invalid {key} setting.")
    if d % (2 * heads) or heads % kv_heads or seq * vocab > 67_108_864:
        raise LocalModelError("Bundle attention or context dimensions exceed desktop limits.")
    if layers * seq * kv_heads * (d // heads) * 8 > 256 * 1024 * 1024:
        raise LocalModelError("Bundle attention cache exceeds the desktop memory limit.")
    model_type = c["ffn_type"]
    common = 2 * d * d + 2 * d * kv_heads * (d // heads) + 2 * d
    if model_type == "dense":
        total = active = vocab * d + d + layers * (common + 3 * d * ffn)
    elif model_type == "moe" and num_experts >= 2:
        fixed = vocab * d + d + layers * (common + d * num_experts + 3 * d * shared)
        total = fixed + layers * 3 * d * expert_ffn * num_experts
        active = fixed + layers * 3 * d * expert_ffn * selected
    else:
        raise LocalModelError("Bundle uses an unsupported Vista model architecture.")
    _integer(total, 1, _MAX_PARAMS)
    return total, active


def _safe_torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise LocalModelError("Local chat requires optional CPU PyTorch 2.6 or newer; "
                              "install it separately, then reopen the app.") from exc
    match = re.match(r"^(\d+)\.(\d+)", str(torch.__version__))
    if not match or tuple(map(int, match.groups())) < (2, 6):
        raise LocalModelError("Local model loading requires CPU PyTorch 2.6 or newer.")
    return torch


def _check_archive(weights: Path) -> None:
    try:
        with zipfile.ZipFile(weights) as archive:
            entries = archive.infolist()
            if len(entries) > 4096:
                raise LocalModelError("Model weights contain too many archive records.")
            root = entries[0].filename.partition("/")[0] if entries else ""
            records = set()
            total = 0
            for item in entries:
                top, _, record = item.filename.partition("/")
                if (not root or top != root or record in records
                        or item.compress_type != zipfile.ZIP_STORED or item.flag_bits & 1
                        or not (record in _ZIP_RECORDS or re.fullmatch(r"data/\d+", record))):
                    raise LocalModelError("Use a Vista tensor-only weights archive, not code or other checkpoint formats.")
                if record in _ZIP_RECORDS and item.file_size > (1_048_576 if record == "data.pkl" else 1024):
                    raise LocalModelError("Model archive metadata exceeds the desktop size limit.")
                records.add(record)
                total += item.file_size
            if total > _MAX_WEIGHTS_BYTES or not {"data.pkl", "version"} <= records:
                raise LocalModelError("Model weights are incomplete or exceed the desktop size limit.")
    except (OSError, zipfile.BadZipFile) as exc:
        raise LocalModelError("The model weights are not a readable Vista tensor archive.") from exc


def _load_bundle(path: str):
    manifest_path, tokenizer_path, weights_path = _bundle_files(path)
    try:
        manifest_raw = _json(manifest_path.read_bytes(), "manifest") if manifest_path else None
        tokenizer_raw = tokenizer_path.read_bytes()
    except OSError as exc:
        raise LocalModelError("The model bundle metadata could not be read.") from exc

    # The market-data, settings, and other non-model paths never import torch.
    torch = _safe_torch()
    from src.language.loss_objective import LOSS_OBJECTIVE_VERSION
    from src.language.model_bundle import BUNDLE_VERSION, ModelManifest
    from src.language.pytorch_transformer import VistaReasoningGPT
    from src.language.tokenizer import BPETokenizer, TOKENIZER_ALGORITHM_VERSION

    manifest = None
    if manifest_raw is not None:
        try:
            manifest = ModelManifest(**manifest_raw)
        except TypeError as exc:
            raise LocalModelError("Bundle manifest does not match the Vista v4 export format.") from exc
        if (manifest.bundle_version != BUNDLE_VERSION or manifest.architecture != "VistaReasoningGPT"
                or manifest.tokenizer_algorithm_version != TOKENIZER_ALGORITHM_VERSION
                or manifest.loss_objective_version != LOSS_OBJECTIVE_VERSION):
            raise LocalModelError("Bundle version, architecture, tokenizer or loss objective is unsupported.")
        if (not isinstance(manifest.training_stage, str) or len(manifest.training_stage) > 100
                or not all(ch.isprintable() for ch in manifest.training_stage)):
            raise LocalModelError("Bundle has an invalid training stage label.")
        sizes = _config_sizes(manifest.model_config)
        if (manifest.parameter_count, manifest.active_parameter_count) != sizes:
            raise LocalModelError("Manifest parameter counts do not match the model configuration.")
        if hashlib.sha256(tokenizer_raw).hexdigest() != manifest.tokenizer_sha256:
            raise LocalModelError("Tokenizer checksum does not match the manifest.")
    tokenizer_payload = _json(tokenizer_raw, "tokenizer")
    try:
        vocab = tokenizer_payload["vocab"]
        if (not isinstance(vocab, dict)
                or not 256 <= len(vocab) <= 65_536
                or not all(type(i) is int and 0 <= i < len(vocab) for i in vocab.values())
                or len(set(vocab.values())) != len(vocab)):
            raise ValueError("invalid vocabulary")
        base = BPETokenizer._base_vocab()
        if not all(vocab.get(tok) == idx for tok, idx in base.items()):
            raise ValueError("invalid base token IDs")
        merges = tokenizer_payload["merges"]
        if not isinstance(merges, list) or len(merges) != len(vocab) - len(base):
            raise ValueError("invalid merges")
        for pair in merges:
            if (not isinstance(pair, list) or len(pair) != 2
                    or not all(isinstance(part, str) and part in base and part.startswith("<byte:") for part in pair)):
                raise ValueError("invalid merge parts")
            merged = pair[0] + pair[1]
            if len(merged) > 4096 or merged in base or vocab.get(merged) != len(base):
                raise ValueError("invalid merged token")
            base[merged] = len(base)
        tokenizer = BPETokenizer._from_payload(tokenizer_payload)
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise LocalModelError("Bundle tokenizer is invalid or has an unsupported vocabulary.") from exc
    if manifest and (tokenizer.fingerprint() != manifest.tokenizer_fingerprint
                     or tokenizer.vocab_size != manifest.vocab_size):
        raise LocalModelError("Tokenizer fingerprint or vocabulary does not match the manifest.")
    _check_archive(weights_path)
    try:
        # Never turn weights_only off or add globals from a supplied artifact.
        # mmap avoids reading the complete checkpoint into a second copy.
        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=True, mmap=True)
    except (OSError, RuntimeError, ValueError, EOFError, UnpicklingError, TypeError) as exc:
        raise LocalModelError("Checkpoint failed tensor-only loading. Use a trusted Vista model export.") from exc
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("model_state_dict"), dict):
        raise LocalModelError("Checkpoint does not contain Vista's model state dictionary.")
    if manifest:
        if (set(checkpoint) != {"config", "loss_objective_version", "model_state_dict"}
                or checkpoint["config"] != manifest.model_config
                or checkpoint["loss_objective_version"] != LOSS_OBJECTIVE_VERSION):
            raise LocalModelError("Checkpoint config or objective does not match the Vista manifest.")
        config = manifest.model_config
        stage = manifest.training_stage
        context = config.get("max_seq_len", 512)
        source = "vista_v4_bundle"
    else:
        if (set(checkpoint) != {"model_config", "model_state_dict", "step"}
                or type(checkpoint["step"]) is not int or checkpoint["step"] < 0):
            raise LocalModelError("Checkpoint does not match the VistaAI 2M dialogue run export.")
        config = checkpoint["model_config"]
        sizes = _config_sizes(config)
        if sizes != (1_878_240, 1_878_240) or config.get("ffn_type", "dense") != "dense":
            raise LocalModelError("Unmanifested checkpoint is not the supported VistaAI 2M dialogue architecture.")
        stage = f"2M dialogue {weights_path.stem} (step {checkpoint['step']})"
        # The trainer explicitly used seq=192. Never claim the entire model
        # context was exercised if the saved constructor configured it larger.
        context = min(config.get("max_seq_len", 512), 192)
        source = "vista_2m_dialogue_checkpoint"
    if config.get("vocab_size", _CONFIG_DEFAULTS["vocab_size"]) != tokenizer.vocab_size:
        raise LocalModelError("Tokenizer vocabulary size does not match the model weights.")
    state = checkpoint["model_state_dict"]
    if len(state) > 4096 or any(
        not isinstance(k, str) or type(v) is not torch.Tensor or v.device.type != "cpu"
        or v.layout != torch.strided or v.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or v.ndim not in (1, 2) or not v.is_contiguous() or v.requires_grad
        for k, v in state.items()
    ):
        raise LocalModelError("Checkpoint contains tensors not supported by desktop inference.")
    if sum(t.numel() for t in state.values()) > sizes[0] + tokenizer.vocab_size * config.get("d_model", 512):
        raise LocalModelError("Checkpoint tensors exceed the manifested model size.")
    if "tok_emb.weight" not in state or "lm_head.weight" not in state or not torch.equal(state["tok_emb.weight"], state["lm_head.weight"]):
        raise LocalModelError("Checkpoint is missing consistent tied Vista token weights.")
    try:
        model = VistaReasoningGPT(**config).to("cpu")
        model.load_state_dict(state, strict=True)
        model.eval()
    except (OSError, RuntimeError, ValueError, TypeError, MemoryError) as exc:
        raise LocalModelError("Checkpoint weights do not match the Vista architecture or exceed available memory.") from exc
    if (model.get_num_params(), model.get_active_params_per_token()) != sizes:
        raise LocalModelError("Checkpoint model dimensions do not match the Vista manifest.")
    metadata = {
        "loaded": True, "architecture": "VistaReasoningGPT", "training_stage": stage,
        "parameter_count": sizes[0], "vocab_size": tokenizer.vocab_size, "context_tokens": context,
        "device": "cpu", "source": source, "tokenizer_manifest_verified": manifest is not None,
    }
    return torch, model, tokenizer, metadata


class LocalModel:
    """An optional local chat component. A failed load keeps the previous model."""

    def __init__(self):
        self._bundle = None
        self._lock = RLock()

    @property
    def loaded(self) -> bool:
        with self._lock:
            return self._bundle is not None

    def load(self, path: str) -> dict:
        with self._lock:
            self._bundle = _load_bundle(path)
            return dict(self._bundle[3])

    def generate(self, turns: list[tuple[str, str]]) -> str:
        from src.language.protocol import ProtocolError, build_chat_prompt, generation_stop_ids
        from src.language.tokenizer import SPECIAL_TOKENS

        with self._lock:
            if self._bundle is None:
                raise LocalModelError("No Vista model bundle is loaded. Choose a trusted local bundle first.")
            if not isinstance(turns, list) or not 0 < len(turns) <= _MAX_TURNS or len(turns) % 2 != 1:
                raise LocalModelError("Send one user message, with at most 12 earlier chat exchanges.")
            for idx, turn in enumerate(turns):
                if (not isinstance(turn, (tuple, list)) or len(turn) != 2
                        or turn[0] != ("user" if idx % 2 == 0 else "assistant")
                        or not isinstance(turn[1], str) or len(turn[1]) > _MAX_TURN_CHARS):
                    raise LocalModelError("Conversation must alternate user and assistant turns; each message is limited to 4,000 characters.")
                if not turn[1].strip() or any(marker in turn[1] for marker in SPECIAL_TOKENS):
                    raise LocalModelError("Messages cannot be empty or contain Vista control tokens.")
            torch, model, tokenizer, metadata = self._bundle
            context = metadata["context_tokens"]
            try:
                latest = tokenizer.encode(build_chat_prompt(turns[-1:]), add_bos=False, add_eos=False)
                new_token_budget = min(_MAX_ANSWER_TOKENS, max(_MIN_ANSWER_TOKENS, context // 4))
                if len(latest) + _MIN_ANSWER_TOKENS > context:
                    raise LocalModelError("That message is too long for this model's context; shorten it and try again.")
                reserve = min(new_token_budget, context - len(latest))
                ids = latest
                # Add previous exchanges only if a complete user/assistant
                # pair and the reserved response still fit the context.
                for start in range(len(turns) - 3, -1, -2):
                    candidate = tokenizer.encode(build_chat_prompt(turns[start:]), add_bos=False, add_eos=False)
                    if len(candidate) + reserve > context:
                        break
                    ids = candidate
                stop = generation_stop_ids(tokenizer) | {tokenizer.vocab[x] for x in SPECIAL_TOKENS}
                with torch.inference_mode():
                    output = model.generate(
                        torch.tensor([ids], dtype=torch.long, device="cpu"),
                        max_new_tokens=reserve, stop_ids=stop, do_sample=False,
                    )
                ids_out = output[0, len(ids):].tolist()
                for i, token in enumerate(ids_out):
                    if token in stop:
                        ids_out = ids_out[:i]
                        break
                answer = tokenizer.decode(ids_out, skip_special=False, errors="replace")
                # Byte chunks can spell a reserved marker even when the model
                # did not emit its dedicated control-token ID.
                for marker in SPECIAL_TOKENS:
                    answer = answer.split(marker, 1)[0]
                answer = "".join(c for c in answer if c.isprintable() or c in "\t\r\n").strip()
            except LocalModelError:
                raise
            except (ProtocolError, RuntimeError, ValueError, IndexError, MemoryError) as exc:
                raise LocalModelError("The local model could not generate a usable reply.") from exc
            if not answer or not any(ch.isprintable() and not ch.isspace() and ch != "�" for ch in answer):
                raise LocalModelError("This checkpoint didn't produce a readable reply. Try a shorter message or a better checkpoint.")
            return answer
