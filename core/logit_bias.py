"""Per-model logit bias profiles.

Reads logit_bias.toml, resolves text entries to token IDs using the model
pack's tokenizer, and attaches a validated bias map to chat requests.
Hot-reloads on file change. Scoped to the chat agent by default so memory
extraction and monitoring verdicts are never biased.
"""
import json
import logging
import math
import tomllib
from pathlib import Path

from config import LOGIT_BIAS_FILE
from core.llm_reasoning import chat_reasoning_enabled

log = logging.getLogger("rag-bot")

_BIAS_MIN, _BIAS_MAX = -100.0, 100.0
_MARKUP_CHARS = set("<>={}[]\"'`")
_MARKUP_WORDS = ("tool_call", "tool_response", "function", "parameter")

_state = {
    "mtime": None,
    "active": None,
    "profiles": {},
    "resolved": {},
    "tokenizers": {},
    "enabled": True,
}


def _valid_bias(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or not (_BIAS_MIN <= value <= _BIAS_MAX):
        return None
    return float(value)


def _looks_structural(text):
    if any(ch in _MARKUP_CHARS for ch in text):
        return True
    lowered = text.lower()
    return any(word in lowered for word in _MARKUP_WORDS)


def _build_tokenizer(tokenizer_dir: Path):
    from tokenizers import Tokenizer, Regex
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import Sequence, Split, ByteLevel
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder

    descriptor = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab = json.loads((tokenizer_dir / "vocab.json").read_text(encoding="utf-8"))
    merges = [
        tuple(line.split())
        for line in (tokenizer_dir / "merges.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]

    vocab_size = descriptor.get("vocab_size")
    if isinstance(vocab_size, int) and len(vocab) != vocab_size:
        log.warning("logit_bias: vocab.json has %d entries but descriptor says %d.", len(vocab), vocab_size)
    n_merges = descriptor.get("n_merges")
    if isinstance(n_merges, int) and len(merges) != n_merges:
        log.warning("logit_bias: merges.txt has %d entries but descriptor says %d.", len(merges), n_merges)

    bpe_kwargs = {"vocab": vocab, "merges": merges, "fuse_unk": False}
    if descriptor.get("ignore_merges"):
        try:
            model = BPE(ignore_merges=True, **bpe_kwargs)
        except TypeError:
            log.warning("logit_bias: installed tokenizers lacks BPE(ignore_merges=...); "
                        "text IDs may differ from the engine. Upgrade tokenizers.")
            model = BPE(**bpe_kwargs)
    else:
        model = BPE(**bpe_kwargs)

    tokenizer = Tokenizer(model)
    pre_pattern = descriptor.get("pre_pattern")
    if pre_pattern:
        tokenizer.pre_tokenizer = Sequence([
            Split(pattern=Regex(pre_pattern), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ])
    else:
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer, descriptor


def _get_tokenizer(tokenizer_dir: str):
    cached = _state["tokenizers"].get(tokenizer_dir)
    if cached is not None:
        return cached
    built = _build_tokenizer(Path(tokenizer_dir))
    _state["tokenizers"][tokenizer_dir] = built
    return built


def _text_ids(tokenizer, text):
    ids = set()
    for variant in {text, " " + text}:
        ids.update(tokenizer.encode(variant, add_special_tokens=False).ids)
    return ids


def _resolve_profile(name, profile):
    bias = {}
    tokenizer = None
    vocab_size = None
    tokenizer_dir = profile.get("tokenizer_dir")
    if tokenizer_dir:
        try:
            tokenizer, descriptor = _get_tokenizer(tokenizer_dir)
            vocab_size = descriptor.get("vocab_size")
        except Exception as e:
            log.warning("logit_bias[%s]: tokenizer load failed (%s); text entries skipped.", name, e)

    for text, value in (profile.get("tokens") or {}).items():
        bias_value = _valid_bias(value)
        if bias_value is None:
            log.warning("logit_bias[%s]: invalid bias %r for %r; skipped.", name, value, text)
            continue
        if _looks_structural(text):
            log.warning("logit_bias[%s]: %r looks like tool markup and may break tool calls.", name, text)
        if tokenizer is None:
            log.warning("logit_bias[%s]: no tokenizer; text entry %r skipped.", name, text)
            continue
        try:
            ids = _text_ids(tokenizer, text)
        except Exception as e:
            log.warning("logit_bias[%s]: could not encode %r (%s); skipped.", name, text, e)
            continue
        if not ids:
            log.warning("logit_bias[%s]: %r resolved to no tokens; skipped.", name, text)
            continue
        log.info("logit_bias[%s]: %r -> ids %s (bias %g)", name, text, sorted(ids), bias_value)
        for token_id in ids:
            if isinstance(vocab_size, int) and token_id >= vocab_size:
                continue
            bias[token_id] = min(bias.get(token_id, bias_value), bias_value)

    for raw_id, value in (profile.get("ids") or {}).items():
        bias_value = _valid_bias(value)
        if bias_value is None:
            log.warning("logit_bias[%s]: invalid bias %r for id %r; skipped.", name, value, raw_id)
            continue
        try:
            token_id = int(raw_id)
        except (TypeError, ValueError):
            log.warning("logit_bias[%s]: invalid token id %r; skipped.", name, raw_id)
            continue
        if token_id < 0 or (isinstance(vocab_size, int) and token_id >= vocab_size):
            log.warning("logit_bias[%s]: token id %d outside vocabulary; skipped.", name, token_id)
            continue
        bias[token_id] = bias_value

    return bias


def _refresh():
    try:
        mtime = LOGIT_BIAS_FILE.stat().st_mtime
    except FileNotFoundError:
        _state.update(mtime=None, active=None, profiles={}, resolved={})
        return
    if mtime == _state["mtime"]:
        return
    _state["mtime"] = mtime
    _state["enabled"] = True
    _state["resolved"] = {}
    try:
        config = tomllib.loads(LOGIT_BIAS_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        log.warning("logit_bias: could not parse %s (%s); bias disabled.", LOGIT_BIAS_FILE, e)
        _state.update(active=None, profiles={}, enabled=False)
        return
    profiles = config.get("profiles") or {}
    active = config.get("active")
    _state["profiles"] = profiles
    _state["active"] = active
    if active and active in profiles:
        _state["resolved"][active] = _resolve_profile(active, profiles[active])
        log.info("logit_bias: profile '%s' active with %d biased token(s).", active, len(_state["resolved"][active]))
    elif active:
        log.warning("logit_bias: active profile '%s' not found in profiles.", active)


def get_logit_bias():
    _refresh()
    if not _state["enabled"]:
        return None
    active = _state["active"]
    if not active:
        return None
    profile = _state["profiles"].get(active) or {}
    if profile.get("scope", "chat") == "chat" and not chat_reasoning_enabled.get():
        return None
    bias = _state["resolved"].get(active)
    if not bias:
        return None
    return {str(token_id): (int(v) if v == int(v) else v) for token_id, v in bias.items()}


def apply_logit_bias(kwargs):
    bias = get_logit_bias()
    if bias:
        kwargs["logit_bias"] = bias
    return kwargs


def disable_active(reason):
    _state["enabled"] = False
    log.warning("logit_bias: disabled profile '%s' after engine rejection (%s). "
                "Edit %s to re-enable.", _state["active"], reason, LOGIT_BIAS_FILE)


def init_logit_bias():
    _refresh()