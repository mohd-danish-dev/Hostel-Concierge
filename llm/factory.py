"""Pick the LLM for each agent from .env. Per-agent overrides: ORCHESTRATOR_MODEL, BOOKING_PROVIDER, ..."""
from core.settings import env
from llm.base import LLMClient


def get_llm(agent: str) -> LLMClient:
    a = agent.upper()
    provider = env(f"{a}_PROVIDER", env("LLM_PROVIDER", "ollama")).lower()
    model = env(f"{a}_MODEL", env("LLM_MODEL", "phi3"))
    mode = env("TOOL_CALL_MODE", "auto").lower()
    if provider == "ollama":
        from llm.ollama import OllamaClient
        return OllamaClient(model, mode)
    if provider == "openai":
        from llm.openai_compat import OpenAICompatClient
        return OpenAICompatClient(model, mode)
    if provider == "gemini":
        from llm.openai_compat import GeminiClient
        return GeminiClient(model, mode)
    if provider in ("anthropic", "claude"):
        from llm.anthropic import AnthropicClient
        return AnthropicClient(model, mode)
    if provider == "loop":  # demo: an agent stuck in a loop, to show limits stopping it
        from llm.fake import LoopingLLM
        return LoopingLLM()
    raise ValueError(f"Unknown LLM_PROVIDER '{provider}'. Use ollama | openai | gemini | anthropic | loop.")
