"""Best-effort structural evidence; telemetry failure cannot fail inference."""
import logging

from .trace_writer import write_trace_event


def emit_observation(event: str, **fields):
    try:
        write_trace_event(event, **fields)
    except (OSError, ValueError, TypeError):
        logging.getLogger(__name__).warning('Visualization event unavailable: %s', event)
