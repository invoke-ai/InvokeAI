"""Remote Worker errors shared with passive invocation and API boundaries."""


class RemoteInvokeError(RuntimeError):
    """Raised when communication with the remote InvokeAI worker fails."""


class RemoteWorkerConfigurationError(ValueError):
    """A submission has an invalid Remote Worker configuration."""
