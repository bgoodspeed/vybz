"""
provider.py

Provider abstraction layer for LLM backends.
Supports Google Gemini and Anthropic Claude.
"""

import os
from typing import Iterator, List, Optional, Protocol, Any
from dotenv import load_dotenv


class Provider(Protocol):
    """Protocol defining the interface for LLM providers."""

    def create_client(self) -> Any:
        """Initialize and return a provider-specific client."""
        ...

    def create_chat(
        self,
        client: Any,
        model: str,
        system_instruction: str,
        temperature: float,
        history: Optional[list] = None,
    ) -> Any:
        """Create a chat session object."""
        ...

    def send_message_stream(self, chat: Any, text: str) -> Iterator[str]:
        """Send a message in an existing chat and yield text chunks."""
        ...

    def generate_stream(
        self,
        client: Any,
        model: str,
        contents: str,
        system_instruction: str,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        """One-shot streaming generation. Yields text chunks."""
        ...

    def generate(
        self,
        client: Any,
        model: str,
        contents: str,
        system_instruction: str,
        temperature: float = 0.7,
    ) -> str:
        """One-shot non-streaming generation. Returns full text."""
        ...

    def list_models(self, client: Any) -> List[str]:
        """List available models."""
        ...

    def get_history(self, chat: Any) -> list:
        """Extract conversation history from a chat object."""
        ...


class GeminiProvider:
    """Provider implementation for Google Gemini via google-genai SDK."""

    def create_client(self) -> Any:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY not found. Please set it in your .env file or environment."
            )
        from google import genai
        return genai.Client(api_key=api_key)

    def create_chat(
        self,
        client: Any,
        model: str,
        system_instruction: str,
        temperature: float,
        history: Optional[list] = None,
    ) -> Any:
        from google.genai import types
        return client.chats.create(
            model=model,
            history=history,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=temperature,
            ),
        )

    def send_message_stream(self, chat: Any, text: str) -> Iterator[str]:
        response_stream = chat.send_message_stream(text)
        for chunk in response_stream:
            if chunk.text:
                yield chunk.text

    def generate_stream(
        self,
        client: Any,
        model: str,
        contents: str,
        system_instruction: str,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        from google.genai import types
        response_stream = client.models.generate_content_stream(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="text/plain",
                system_instruction=system_instruction,
            ),
        )
        for chunk in response_stream:
            if chunk.text:
                yield chunk.text

    def generate(
        self,
        client: Any,
        model: str,
        contents: str,
        system_instruction: str,
        temperature: float = 0.7,
    ) -> str:
        from google.genai import types
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction,
        )
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        return response.text or ""

    def list_models(self, client: Any) -> List[str]:
        model_list: List[str] = []
        for model in client.models.list():
            if "generateContent" in model.supported_actions:
                model_list.append(model.name)
        return model_list

    def get_history(self, chat: Any) -> list:
        try:
            return chat.get_history()
        except AttributeError:
            return getattr(chat, "_history", [])


class _ClaudeChat:
    """Internal chat state wrapper for Claude's stateless messages API."""

    def __init__(self, client: Any, model: str, system_instruction: str, temperature: float, history: Optional[list] = None):
        self.client = client
        self.model = model
        self.system = system_instruction
        self.temperature = temperature
        self.messages: list = list(history) if history else []


class ClaudeProvider:
    """Provider implementation for Anthropic Claude."""

    DEFAULT_MODELS = [
        "claude-sonnet-4-5-20250929",
        "claude-haiku-4-5-20251001",
        "claude-opus-4-6",
    ]

    def create_client(self) -> Any:
        load_dotenv()
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY not found. Please set it in your .env file or environment."
            )
        import anthropic
        return anthropic.Anthropic(api_key=api_key)

    def create_chat(
        self,
        client: Any,
        model: str,
        system_instruction: str,
        temperature: float,
        history: Optional[list] = None,
    ) -> _ClaudeChat:
        return _ClaudeChat(
            client=client,
            model=model,
            system_instruction=system_instruction,
            temperature=temperature,
            history=history,
        )

    def send_message_stream(self, chat: _ClaudeChat, text: str) -> Iterator[str]:
        chat.messages.append({"role": "user", "content": text})
        full_response: list = []

        with chat.client.messages.stream(
            model=chat.model,
            max_tokens=8192,
            system=chat.system,
            temperature=chat.temperature,
            messages=chat.messages,
        ) as stream:
            for text_chunk in stream.text_stream:
                full_response.append(text_chunk)
                yield text_chunk

        chat.messages.append({"role": "assistant", "content": "".join(full_response)})

    def generate_stream(
        self,
        client: Any,
        model: str,
        contents: str,
        system_instruction: str,
        temperature: float = 0.7,
    ) -> Iterator[str]:
        messages = [{"role": "user", "content": contents}]
        with client.messages.stream(
            model=model,
            max_tokens=8192,
            system=system_instruction,
            temperature=temperature,
            messages=messages,
        ) as stream:
            for text_chunk in stream.text_stream:
                yield text_chunk

    def generate(
        self,
        client: Any,
        model: str,
        contents: str,
        system_instruction: str,
        temperature: float = 0.7,
    ) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=8192,
            system=system_instruction,
            temperature=temperature,
            messages=[{"role": "user", "content": contents}],
        )
        return response.content[0].text if response.content else ""

    def list_models(self, client: Any) -> List[str]:
        return list(self.DEFAULT_MODELS)

    def get_history(self, chat: _ClaudeChat) -> list:
        return list(chat.messages)


# Default models per provider
DEFAULT_MODELS = {
    "gemini": "gemini-3-flash-preview",
    "claude": "claude-sonnet-4-5-20250929",
}


def get_provider(name: str) -> Provider:
    """Factory function to get a provider by name."""
    providers = {
        "gemini": GeminiProvider,
        "claude": ClaudeProvider,
    }
    name = name.lower()
    if name not in providers:
        raise ValueError(f"Unknown provider '{name}'. Available: {', '.join(providers)}")
    return providers[name]()
