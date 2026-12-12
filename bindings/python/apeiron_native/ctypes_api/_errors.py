"""Shared exception types for apeiron_native."""


class ApeironError(RuntimeError):
    """An ``aprn_*`` C API call or arena-layout operation failed.

    For failures that originate in the C library, ``last_error`` carries the
    text most recently reported by ``aprn_last_error()`` (``None`` when the
    library reported nothing), and ``api`` names the failing ``aprn_*``
    function when known.
    """

    def __init__(self, message, *, last_error=None, api=None):
        super().__init__(message)
        self.last_error = last_error
        self.api = api
