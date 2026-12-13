import contextvars
import logging
from contextlib import asynccontextmanager
from openai import BadRequestError
from core.console import print_completion

log = logging.getLogger("rag-bot")

# True => this request may reason (chat agent). Default False => reasoning off.
chat_reasoning_enabled: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "chat_reasoning_enabled", default=False
)

_TEMPLATE_KWARGS_KEY = "chat_template_kwargs"
_installed = False


@asynccontextmanager
async def chat_reasoning():
    """Opt the current task into reasoning (wrap the chat agent run with this)."""
    token = chat_reasoning_enabled.set(True)
    try:
        yield
    finally:
        chat_reasoning_enabled.reset(token)


def _apply_reasoning_policy(kwargs: dict) -> dict:
    """Force the reasoning level explicitly on every request.
    Chat path (contextvar True)  -> reasoning_effort: high (Strata xhigh)
    Everything else (memory etc) -> reasoning_effort: none (thinking off)
    reasoning_effort is Strata's first-class control; enable_thinking is kept
    in chat_template_kwargs for llama.cpp/vLLM compatibility. Explicit on BOTH
    paths so behaviour never depends on the server default, and the active
    level is verifiable in traffic.
    """
    thinking = bool(chat_reasoning_enabled.get())
    extra_body = kwargs.get("extra_body")
    extra_body = dict(extra_body) if extra_body else {}
    extra_body["reasoning_effort"] = "high" if thinking else "none"
    template_kwargs = dict(extra_body.get(_TEMPLATE_KWARGS_KEY) or {})
    template_kwargs["enable_thinking"] = thinking
    extra_body[_TEMPLATE_KWARGS_KEY] = template_kwargs
    kwargs["extra_body"] = extra_body
    log.debug("Reasoning policy: reasoning_effort=%s", extra_body["reasoning_effort"])
    return kwargs

def _log_completion_to_console(response) -> None:
    """Print a finished chat completion as structured console blocks."""
    try:
        msg = response.choices[0].message
    except Exception:
        return
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning is None:
        reasoning = (getattr(msg, "model_extra", None) or {}).get("reasoning_content")
    tool_calls = []
    for tc in (getattr(msg, "tool_calls", None) or []):
        fn = getattr(tc, "function", None)
        if fn is not None:
            tool_calls.append((getattr(fn, "name", "?"), getattr(fn, "arguments", "")))
    print_completion(reasoning or "", getattr(msg, "content", None) or "", tool_calls, source="chat")

def install_reasoning_patch() -> None:
    """Monkey-patch the OpenAI SDK. Call once at startup before any LLM request."""
    global _installed
    if _installed:
        return

    try:
        from openai.resources.chat.completions import AsyncCompletions, Completions
    except Exception:
        log.exception("Could not import OpenAI SDK; reasoning control NOT installed.")
        return

    async_create = AsyncCompletions.create

    async def _patched_async_create(self, *args, **kwargs):
        from core.logit_bias import apply_logit_bias, disable_active
        kwargs = _apply_reasoning_policy(kwargs)
        kwargs = apply_logit_bias(kwargs)
        try:
            response = await async_create(self, *args, **kwargs)
        except BadRequestError as e:
            if kwargs.get("logit_bias") and "logit_bias" in str(e).lower():
                log.warning("logit_bias rejected by the engine; disabling bias and retrying once: %s", e)
                disable_active(str(e))
                kwargs.pop("logit_bias", None)
                response = await async_create(self, *args, **kwargs)
            else:
                raise
        if chat_reasoning_enabled.get() and not kwargs.get("stream"):
            try:
                _log_completion_to_console(response)
            except Exception:
                log.debug("Console completion block failed", exc_info=True)
        return response

    AsyncCompletions.create = _patched_async_create

    sync_create = Completions.create

    def _patched_sync_create(self, *args, **kwargs):
        from core.logit_bias import apply_logit_bias
        kwargs = _apply_reasoning_policy(kwargs)
        kwargs = apply_logit_bias(kwargs)
        return sync_create(self, *args, **kwargs)

    Completions.create = _patched_sync_create

    _installed = True
    log.info("Reasoning control installed: thinking OFF by default, chat agent opts in.")