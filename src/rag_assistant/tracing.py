"""Optional Langfuse tracing — enabled automatically when keys are present."""

from .config import get_settings


def get_callbacks() -> list:
    s = get_settings()
    if not s.tracing_enabled:
        return []
    try:
        from langfuse.callback import CallbackHandler
    except ImportError:
        return []
    return [
        CallbackHandler(
            public_key=s.langfuse_public_key,
            secret_key=s.langfuse_secret_key,
            host=s.langfuse_host,
        )
    ]
