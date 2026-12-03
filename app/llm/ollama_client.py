
import httpx

from app.core.config import get_settings


class OllamaClient:

    def __init__(self):
        settings = get_settings()

        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.timeout = httpx.Timeout(
        connect=15.0,
        read=900.0,
        write=60.0,
       pool=15.0,
      )

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> dict:
        """
        Send a chat request to Ollama.
        Supports native tool calling.
        """

        payload = {
           "model": self.model,
           "messages": messages,
           "stream": False,
           "options": {
               "num_gpu": 0,
               "num_ctx": 2048,
               "num_predict": 128,
           },
        }

        if tools is not None:
            payload["tools"] = tools

        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )

            response.raise_for_status()

        except httpx.ConnectError as error:
            raise RuntimeError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            ) from error

        except httpx.TimeoutException as error:
            raise RuntimeError(
                "Ollama request timed out."
            ) from error

        except httpx.HTTPStatusError as error:
            raise RuntimeError(
                f"Ollama returned HTTP {error.response.status_code}: "
                f"{error.response.text[:500]}"
            ) from error

        data = response.json()
        message = data.get("message")

        if not isinstance(message, dict):
            raise RuntimeError(
                "Invalid response received from Ollama."
            )

        return message

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """
        Generate a text response without tool calling.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        messages = []

        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        message = self.chat(messages=messages)

        content = message.get("content")

        if not isinstance(content, str):
            raise RuntimeError(
                "Ollama did not return a valid text response."
            )

        return content


_ollama_client = None


def get_ollama_client() -> OllamaClient:
    global _ollama_client

    if _ollama_client is None:
        _ollama_client = OllamaClient()

    return _ollama_client
