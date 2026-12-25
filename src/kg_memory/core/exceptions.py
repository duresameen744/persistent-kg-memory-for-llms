"""Project-specific exceptions."""


class KGMemoryError(Exception):
    """Base class for all errors raised by kg_memory."""


class ConfigurationError(KGMemoryError):
    """A configuration value is missing or inconsistent."""


class LLMError(KGMemoryError):
    """The language-model provider failed after retries."""


class MalformedLLMOutput(LLMError):
    """The provider answered, but its output could not be parsed."""


class EntityNotFound(KGMemoryError):
    """A requested entity id is not present in the graph."""


class DatasetUnavailable(KGMemoryError):
    """A benchmark file is missing; run ``scripts/prepare_data.py`` first."""
