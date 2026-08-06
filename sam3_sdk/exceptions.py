class SAM3Error(RuntimeError):
    """Base exception raised by the SAM3 TensorRT SDK."""


class ModelCompatibilityError(SAM3Error):
    """The packaged engines are incompatible with the current runtime or GPU."""


class InvalidInputError(SAM3Error, ValueError):
    """The image or prompt is invalid."""
