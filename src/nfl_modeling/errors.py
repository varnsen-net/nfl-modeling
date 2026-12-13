"""The pipeline's own exception."""


class StageError(Exception):
    """Raised when a stage can't continue, for a reason the message fully explains.

    The CLI prints the message without a traceback. Let other exceptions through
    unless catching one adds something the traceback doesn't.
    """
