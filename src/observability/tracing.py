"""Optional OpenTelemetry tracing. Everything here is a no-op unless setup_tracing() was called and the
opentelemetry packages are installed, so the project (and CI) run without them."""
import json
import os
from contextlib import contextmanager

from src import config

try:
    from opentelemetry import context as _otel_context
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
    AVAILABLE = True
except ImportError:
    AVAILABLE = False
    SpanExporter = object

_tracer = None
DEFAULT_PATH = config.ROOT / "traces" / "spans.jsonl"


class JsonlSpanExporter(SpanExporter):
    """One compact JSON line per finished span."""

    def __init__(self, path=None):
        self.path = os.fspath(path or DEFAULT_PATH)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)

    def export(self, spans):
        with open(self.path, "a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps({
                    "name": s.name,
                    "trace_id": format(s.context.trace_id, "032x"),
                    "span_id": format(s.context.span_id, "016x"),
                    "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                    "duration_ms": round((s.end_time - s.start_time) / 1e6, 1),
                    "status": s.status.status_code.name,
                    "attributes": dict(s.attributes or {}),
                }) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        pass

    def force_flush(self, timeout_millis=30000):
        return True


def _otlp_exporter():
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        return OTLPSpanExporter()
    except ImportError:
        print("OTEL_EXPORTER_OTLP_ENDPOINT is set but the OTLP exporter is not installed; writing JSONL instead.")
        return None


def setup_tracing(exporter=None, path=None):
    global _tracer
    if not AVAILABLE:
        raise RuntimeError("opentelemetry-sdk is not installed: pip install opentelemetry-sdk")
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter or _otlp_exporter() or JsonlSpanExporter(path)))
    _tracer = provider.get_tracer("macro-event-retriever")
    return provider


def disable():
    global _tracer
    _tracer = None


def current_context():
    return _otel_context.get_current() if _tracer is not None else None


def set_attrs(sp, **kw):
    if sp is None:
        return
    for k, v in kw.items():
        if v is None:
            continue
        if isinstance(v, (list, tuple, set, dict)):
            v = json.dumps(sorted(v) if isinstance(v, set) else v)[:500]
        sp.set_attribute(k, v)


@contextmanager
def span(name, attrs=None, parent_ctx=None):
    if _tracer is None:
        yield None
        return
    with _tracer.start_as_current_span(name, context=parent_ctx) as sp:
        set_attrs(sp, **(attrs or {}))
        yield sp