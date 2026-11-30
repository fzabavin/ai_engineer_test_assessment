"""OpenRouter settings, endpoint constants, and upstream request builders.

This module is the single source of the upstream contract: the OpenRouter
base URL and chat-completions path, the environment-driven settings
(``OPENROUTER_API_KEY``) read from the process
environment with a ``.env`` fallback, the header builder that authenticates
the gateway's own key upstream, and the URL builder the route forwards to.
Nothing else in the gateway talks to OpenRouter directly.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict

OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1'
CHAT_COMPLETIONS_PATH = '/chat/completions'

_CONTENT_TYPE = 'application/json'
_ACCEPT = 'application/json'
_HTTP_REFERER = 'https://github.com/fzabavin/ai_engineer_test_assessment'
_X_TITLE = 'ai-gateway-assessment'


class Settings(BaseSettings):  # type: ignore[misc]
    """Environment-driven gateway settings.

    The field is required: it must exist in the process environment or in
    the ``.env`` file next to the working directory. Real environment
    variables take precedence over ``.env`` values.
    """

    model_config = SettingsConfigDict(env_file='.env')

    openrouter_api_key: str


def get_settings() -> Settings:
    """Read the settings from the environment.

    A fresh ``Settings`` is constructed on every call so runtime
    environment changes (test monkeypatching, process managers) are picked
    up without a restart.

    Returns
    -------
    Settings
        The resolved ``OPENROUTER_API_KEY``.
    """
    return Settings()


def upstream_headers(api_key: str) -> dict[str, str]:
    """Build the OpenRouter upstream headers with the gateway's key.

    Mints a fresh dict carrying the upstream ``Authorization: Bearer`` and
    OpenRouter's optional attribution headers. The client's own
    ``Authorization`` is never forwarded — only this gateway key is.

    Parameters
    ----------
    api_key : str
        The gateway's resolved OpenRouter key.

    Returns
    -------
    dict[str, str]
        Headers safe to send to OpenRouter.
    """
    return {
        'Authorization': f'Bearer {api_key}',
        'Content-Type': _CONTENT_TYPE,
        'Accept': _ACCEPT,
        'HTTP-Referer': _HTTP_REFERER,
        'X-Title': _X_TITLE,
    }


def build_upstream_url() -> str:
    """Join the OpenRouter base URL with the chat-completions path.

    Returns
    -------
    str
        The absolute chat-completions endpoint URL.
    """
    return f'{OPENROUTER_BASE_URL}{CHAT_COMPLETIONS_PATH}'
