"""Read-only visualization routes; request handles are opaque capabilities."""
from fastapi import HTTPException, Query

from mm_infer.observability.request_index import RequestIndex


def register_observability(app, settings):
    index = RequestIndex(settings.main_trace_path)
    app.state.observability = index

    @app.get('/mm-infer/v1/observability/runtime')
    def runtime():
        return dict(schema_version=1, run_id=index.run_id,
                    source='gateway_startup_config',
                    config=settings.observability_config,
                    capabilities=dict(prompt_view=True, subquery=True, canonical_commit=True,
                                      engines=False, speculative=False),
                    retention_s=index.ttl_s, max_events=index.max_events)

    @app.get('/mm-infer/v1/observability/requests/{handle}')
    def snapshot(handle: str):
        try:
            data = index.snapshot(handle)
            data["config_digest"] = settings.observability_config.get("config_digest")
            return data
        except KeyError:
            raise HTTPException(404, 'Observation unavailable or expired') from None

    @app.get('/mm-infer/v1/observability/requests/{handle}/events')
    def events(handle: str, cursor: str | None = Query(None, max_length=8192),
               limit: int = Query(200, ge=1, le=500)):
        try:
            return index.events(handle, cursor, limit)
        except KeyError:
            raise HTTPException(404, 'Observation unavailable or expired') from None
