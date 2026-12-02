#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Modal LLM service implementation using OpenAI-compatible interface."""

import os
from dataclasses import dataclass

from loguru import logger

from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.utils.types import is_given


@dataclass
class ModalLLMSettings(BaseOpenAILLMService.Settings):
    """Settings for ModalLLMService."""

    pass


class ModalLLMService(OpenAILLMService):
    """A service for interacting with Modal Model APIs using the OpenAI-compatible interface.

    This service extends OpenAILLMService to connect to Modal's OpenAI-compatible
    inference gateway while maintaining full compatibility with OpenAI's interface
    and functionality.
    """

    # Modal Model APIs run on OpenAI-compatible inference servers that don't
    # support the "developer" message role.
    # This value is used by BaseOpenAILLMService when calling the adapter.
    supports_developer_role = False

    Settings = ModalLLMSettings
    _settings: Settings
    _requires_api_key = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """Initialize the Modal LLM service.

        Args:
            api_key: The Modal proxy token, combined as ``<token id>.<token secret>``.
                Defaults to the ``MODAL_PROXY_TOKEN`` environment variable, or the
                ``MODAL_PROXY_TOKEN_ID`` and ``MODAL_PROXY_TOKEN_SECRET`` pair.
            base_url: The base URL for Modal inference. Defaults to the shared
                inference gateway in the region of the endpoint hostname given as
                the model, e.g. ``"https://inference.us-west.modal.direct/v1"`` for
                a model of ``my-endpoint.us-west.modal.direct``. Set to a dedicated
                Endpoint or self-hosted server URL to bypass the shared gateway.
            settings: Runtime-updatable settings. ``model`` is required: the
                endpoint hostname, e.g. ``my-endpoint.us-west.modal.direct``.
            **kwargs: Additional keyword arguments passed to OpenAILLMService.

        Raises:
            ValueError: If no model is provided.
        """
        if not api_key:
            api_key = os.environ.get("MODAL_PROXY_TOKEN")
        if not api_key:
            token_id = os.environ.get("MODAL_PROXY_TOKEN_ID")
            token_secret = os.environ.get("MODAL_PROXY_TOKEN_SECRET")
            if token_id and token_secret:
                api_key = f"{token_id}.{token_secret}"

        # Initialize default_settings with hardcoded defaults
        default_settings = self.Settings()

        # Apply settings delta (canonical API, always wins)
        if settings is not None:
            default_settings.apply_update(settings)

        model = default_settings.model
        if not is_given(model) or model is None:
            raise ValueError(
                f"{type(self).__name__} requires a model: the Modal endpoint hostname, "
                f'e.g. "my-endpoint.us-west.modal.direct".'
            )

        if base_url is None:
            region = model.split(".")[-3] if model.endswith(".modal.direct") else "us-west"
            base_url = f"https://inference.{region}.modal.direct/v1"

        super().__init__(api_key=api_key, base_url=base_url, settings=default_settings, **kwargs)

    def create_client(self, api_key=None, base_url=None, **kwargs):
        """Create OpenAI-compatible client for Modal inference.

        Args:
            api_key: The API key for authentication. If None, uses instance default.
            base_url: The base URL for the API. If None, uses instance default.
            **kwargs: Additional keyword arguments for client configuration.

        Returns:
            An OpenAI-compatible client configured for Modal inference.
        """
        logger.debug(f"Creating Modal client with api {base_url}")
        return super().create_client(api_key, base_url, **kwargs)
