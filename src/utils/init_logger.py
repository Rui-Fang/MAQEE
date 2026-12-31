import os
import sys
import threading
from datetime import datetime
from pathlib import Path

from loguru import logger


class _TraceTee:
    """Mirror a text stream while preserving its normal terminal behavior."""

    def __init__(self, stream, trace_handle, lock):
        self._stream = stream
        self._trace_handle = trace_handle
        self._lock = lock

    def write(self, data):
        with self._lock:
            result = self._stream.write(data)
            self._trace_handle.write(data)
        return result

    def flush(self):
        with self._lock:
            self._stream.flush()
            self._trace_handle.flush()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _mirror_process_streams_to_trace() -> Path:
    default_trace = Path(__file__).resolve().parents[2] / "trace.log"
    trace_file = Path(os.environ.get("MAQEE_TRACE_LOG", default_trace)).expanduser()
    trace_file.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(sys.stdout, _TraceTee) and isinstance(sys.stderr, _TraceTee):
        return trace_file

    trace_handle = trace_file.open("a", encoding="utf-8", buffering=1)
    lock = threading.RLock()
    sys.stdout = _TraceTee(sys.stdout, trace_handle, lock)
    sys.stderr = _TraceTee(sys.stderr, trace_handle, lock)
    return trace_file


def init_logger(output_path, stdout_level="INFO"):
    """
    Initialize the logger with specified output path and logging level.

    Args:
        output_path (str): Directory path to store log files
        level (str): Log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
    """
    logger.remove()
    _mirror_process_streams_to_trace()
    logger.add(
        sys.stdout,
        format="<y> {time:HH:mm:SS}</y> - <c>{elapsed}</c> |" + " <lvl>{message}</lvl>",
        level=stdout_level,
    )
    log_file = os.path.join(output_path, f"{datetime.now().strftime('%Y-%m-%d')}.log")
    logger.add(
        log_file,
        level="DEBUG",
        format="|{time:YYYY-MM-DD HH:mm:ss} - <g>{elapsed}</g>" + " - {level} - <lvl>{message}</lvl>",
    )
