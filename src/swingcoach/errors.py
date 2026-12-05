"""Errors whose messages are safe to show to the person running the app."""


class SwingCoachError(Exception):
    """A problem the user can act on. The message is the whole explanation."""


class VideoError(SwingCoachError):
    """The clip could not be read or written."""


class PoseError(SwingCoachError):
    """The body could not be measured."""


class GrokError(SwingCoachError):
    """The coaching report could not be written by Grok."""
