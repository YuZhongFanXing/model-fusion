"""Read a request timeline from a local run archive, including after restart."""
import argparse
import json
from pathlib import Path


def rows(path):
    with path.open() as source:
        for line in source:
            try:
                yield json.loads(line)
            except ValueError:
                continue  # A live or interrupted writer can leave a partial tail.


def timeline(run, identity, *, with_host=False):
    files = sorted(run.glob("events-*.jsonl"))
    attempts = set()
    for path in files:
        for row in rows(path):
            if identity in (row.get("attempt_id"), row.get("public_request_id"), row.get("response_id"),
                            row.get("backend_id"), row.get("engine_request_id")) and row.get("attempt_id"):
                attempts.add(row["attempt_id"])
    if not attempts:
        return []
    events = [row for path in files for row in rows(path) if row.get("attempt_id") in attempts]
    engines = {r["engine_request_id"]: r["attempt_id"] for r in events if r.get("engine_request_id")}
    trace = run / "main-trace.jsonl"
    if engines and trace.exists():
        for row in rows(trace):
            rid = row.get("request_id")
            if rid in engines and row.get("event") in ("prompt_view_built", "subquery_rollover",
                                                       "request_summary", "lifecycle_finish", "lifecycle_abort"):
                fields = {k: row[k] for k in ("event", "ts_s", "domain_token_count", "source_token_count",
                          "commit_count", "committed_token_count", "canonical_index", "final_error_code") if k in row}
                events.append(dict(fields, engine_request_id=rid, attempt_id=engines[rid]))
    events.sort(key=lambda row: row["ts_s"])
    arrivals = {row["attempt_id"]: row["ts_s"] for row in events if row["event"] == "gateway_received"}
    for row in events:
        arrival = arrivals.get(row["attempt_id"])
        if arrival is not None:
            row["since_received_ms"] = round((row["ts_s"] - arrival) * 1000, 3)
    host = run / "host.jsonl"
    if with_host and host.is_file():
        # Host-wide data is time-correlated evidence, including with concurrent requests.
        windows = {}
        for row in events:
            start, end = windows.get(row["attempt_id"], (row["ts_s"], row["ts_s"]))
            windows[row["attempt_id"]] = min(start, row["ts_s"]), max(end, row["ts_s"])
        for row in rows(host):
            stamp = row.get("occurred_ts_s", row["ts_s"])
            if any(start - 5 <= stamp <= end + 5 for start, end in windows.values()):
                events.append(row)
        events.sort(key=lambda row: row.get("occurred_ts_s", row["ts_s"]))
    return events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id", help="public request, attempt, backend or engine request ID")
    parser.add_argument("--run", type=Path, default=Path("var/trace/baseline/current"))
    parser.add_argument("--with-host", action="store_true", help="include host events within 5s of each request interval")
    args = parser.parse_args()
    result = timeline(args.run.resolve(), args.id, with_host=args.with_host)
    if not result:
        parser.exit(1, "No matching request in the selected run.\n")
    for row in result:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
