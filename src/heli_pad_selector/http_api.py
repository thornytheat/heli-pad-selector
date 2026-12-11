"""Standard-library ThreadingHTTPServer API for emergency helicopter landing-zone selection."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from heli_pad_selector.airfield_ckpt_wal import (
    CheckpointLedgerError,
    IdempotencyConflictError,
    OptimisticLockError,
)
from heli_pad_selector.dispatch_grad_acc import GradientFenceError
from heli_pad_selector.pipeline import HeliPadSelectionPipeline
from heli_pad_selector.rotor_hazard_gate import StalePolicyEpochError
from heli_pad_selector.sector_shard_fold import SectorFoldError
from heli_pad_selector.sortie_site_in import LandingZoneTelemetry, SiteIngestionError

ROUTE_CATALOG: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service and ledger liveness check"},
    {"method": "GET", "path": "/routes", "summary": "List available HTTP endpoints"},
    {"method": "POST", "path": "/api/v1/helipad/commit", "summary": "Submit landing-zone telemetry batch"},
    {"method": "GET", "path": "/api/v1/helipad/versions", "summary": "Inspect airfield checkpoint versions and holds"},
    {"method": "POST", "path": "/api/v1/helipad/rollback", "summary": "Roll back model version and bump policy epoch"},
    {"method": "POST", "path": "/api/v1/helipad/retract", "summary": "Retract late-invalidated landing zones"},
)


class HeliPadHttpRouter:
    """Pure in-process HTTP router decoupled from socket transport for fast testing."""

    def __init__(self, pipeline: HeliPadSelectionPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        verb = method.upper()

        try:
            if verb == "GET" and path == "/healthz":
                active = self._pipeline.ledger.get_active_version()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "heli_pad_selector",
                    "active_version_id": active.version_id,
                    "active_policy_epoch": active.policy_epoch,
                    "journal_mode": self._pipeline.ledger.journal_mode,
                }

            if verb == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)}

            if verb == "GET" and path == "/api/v1/helipad/versions":
                limit_vals = query.get("limit", ["50"])
                limit = max(1, min(500, int(limit_vals[0])))
                return HTTPStatus.OK, self._pipeline.get_versions_overview(limit=limit)

            if verb == "POST" and path == "/api/v1/helipad/commit":
                return self._handle_commit(body or {})

            if verb == "POST" and path == "/api/v1/helipad/rollback":
                return self._handle_rollback(body or {})

            if verb == "POST" and path == "/api/v1/helipad/retract":
                return self._handle_retract(body or {})

            return HTTPStatus.NOT_FOUND, {"error": f"Unknown route {verb} {path}"}
        except (SiteIngestionError, ValueError, KeyError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "bad_request"}
        except (OptimisticLockError, IdempotencyConflictError, StalePolicyEpochError, GradientFenceError, SectorFoldError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc), "code": "version_or_epoch_conflict"}
        except CheckpointLedgerError as exc:
            return HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc), "code": "ledger_error"}

    def _handle_commit(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        commit_key = str(body["commit_key"])
        sortie_id = str(body.get("sortie_id", commit_key))
        cutoff_ts_s = int(body["cutoff_ts_s"])
        active_epoch = self._pipeline.ledger.get_active_version().policy_epoch
        policy_epoch = int(body.get("policy_epoch", active_epoch))
        micro_batch_size = int(body.get("micro_batch_size", 4))
        expected_ver = body.get("expected_version_id")
        raw_candidates = body.get("candidates", [])
        if not isinstance(raw_candidates, list):
            raise SiteIngestionError("candidates must be a JSON array")

        candidates = [
            LandingZoneTelemetry.from_dict(item, default_epoch=policy_epoch)
            for item in raw_candidates
        ]
        summary = self._pipeline.commit_sortie_batch(
            commit_key=commit_key,
            sortie_id=sortie_id,
            cutoff_ts_s=cutoff_ts_s,
            candidates=candidates,
            micro_batch_size=micro_batch_size,
            expected_version_id=int(expected_ver) if expected_ver is not None else None,
            policy_epoch=policy_epoch,
        )
        return HTTPStatus.OK, summary.to_dict()

    def _handle_rollback(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target_version_id = int(body["target_version_id"])
        receipt = self._pipeline.rollback_version(target_version_id=target_version_id)
        return HTTPStatus.OK, {
            "new_version_id": receipt.new_version_id,
            "previous_version_id": receipt.previous_version_id,
            "restored_from_version_id": receipt.restored_from_version_id,
            "new_policy_epoch": receipt.new_policy_epoch,
            "state_digest": receipt.state_digest,
            "weights": [round(w, 6) for w in receipt.snapshot.weights],
            "bias": round(receipt.snapshot.bias, 6),
        }

    def _handle_retract(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        retract_commit_key = str(body["retract_commit_key"])
        source_commit_key = str(body["source_commit_key"])
        site_ids = body.get("site_ids", [])
        if not isinstance(site_ids, list) or not site_ids:
            raise ValueError("site_ids must be a non-empty list")
        expected_ver = body.get("expected_version_id")
        receipt = self._pipeline.retract_sites(
            retract_commit_key=retract_commit_key,
            source_commit_key=source_commit_key,
            site_ids=[str(sid) for sid in site_ids],
            expected_version_id=int(expected_ver) if expected_ver is not None else None,
        )
        return HTTPStatus.OK, {
            "retract_commit_key": receipt.retract_commit_key,
            "source_commit_key": receipt.source_commit_key,
            "version_id": receipt.version_id,
            "policy_epoch": receipt.policy_epoch,
            "retracted_count": receipt.retracted_count,
            "remaining_active_count": receipt.remaining_active_count,
            "new_state_digest": receipt.new_state_digest,
            "idempotent_replay": receipt.idempotent_replay,
        }


def create_http_server(
    host: str,
    port: int,
    pipeline: HeliPadSelectionPipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to host:port using HeliPadHttpRouter."""
    router = HeliPadHttpRouter(pipeline)

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path, None)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw_body.decode("utf-8"))
                if not isinstance(parsed, dict):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON body must be an object"})
                    return
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return
            status, payload = router.dispatch("POST", self.path, parsed)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    return ThreadingHTTPServer((host, port), _Handler)
