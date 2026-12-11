"""Causal sortie telemetry ingestion, mask isolation, and canonical ordering."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Iterable, Sequence

from heli_pad_selector.sortie_site_in.contracts import (
    SENTINEL_SITE_PREFIXES,
    LandingZoneTelemetry,
    PadReconciliation,
    PadReportFact,
    SanitizedSiteRecord,
    SanitizedSiteSlice,
    SiteIngestionError,
    SortieWindowSpec,
)


def _is_finite_tuple(values: Sequence[float]) -> bool:
    return all(math.isfinite(val) for val in values)


def _is_sentinel_site(site_id: str) -> bool:
    cleaned = site_id.strip().upper()
    if not cleaned:
        return True
    return any(cleaned.startswith(prefix) for prefix in SENTINEL_SITE_PREFIXES)


def _compute_record_digest(item: LandingZoneTelemetry) -> str:
    payload = {
        "site_id": item.site_id.strip(),
        "sector_id": item.sector_id.strip(),
        "captured_at_s": item.captured_at_s,
        "slope_deg": round(item.slope_deg, 9),
        "density_alt_ft": round(item.density_alt_ft, 9),
        "crosswind_kt": round(item.crosswind_kt, 9),
        "approach_clearance_m": round(item.approach_clearance_m, 9),
        "wire_proximity_m": round(item.wire_proximity_m, 9),
        "dust_index": round(item.dust_index, 9),
        "label_suitability": round(item.label_suitability, 9),
        "sample_weight": round(item.sample_weight, 9),
        "obstructed": item.obstructed,
        "is_padding": item.is_padding,
        "policy_epoch": item.policy_epoch,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


class SortieSiteIngestor:
    """Sanitizes raw helicopter landing-zone observations into causal canonical slices."""

    def __init__(self, strict_sector_scope: bool = True) -> None:
        self._strict_sector_scope = strict_sector_scope

    def ingest(
        self,
        candidates: Iterable[LandingZoneTelemetry],
        window: SortieWindowSpec,
    ) -> SanitizedSiteSlice:
        """Filter causal violations, isolate obstructed/padding zones, and canonically sort."""
        window.validate()
        allowed = set(window.allowed_sectors)
        sanitized: list[SanitizedSiteRecord] = []
        causal_rejected = 0
        invalid_rejected = 0

        for raw in candidates:
            if raw.captured_at_s > window.cutoff_ts_s or raw.captured_at_s < window.min_ts_s:
                causal_rejected += 1
                continue
            sector_id = raw.sector_id.strip()
            site_id = raw.site_id.strip()
            if not sector_id:
                invalid_rejected += 1
                continue
            if allowed and self._strict_sector_scope and sector_id not in allowed:
                invalid_rejected += 1
                continue

            features = raw.feature_vector()
            extras = (
                raw.wire_proximity_m,
                raw.dust_index,
                raw.label_suitability,
                raw.sample_weight,
            )
            if not (_is_finite_tuple(features) and _is_finite_tuple(extras)):
                invalid_rejected += 1
                continue

            mask_reason = self._classify_mask(raw, site_id)
            if mask_reason:
                active_mask = 0
                effective_weight = 0.0
            else:
                if raw.sample_weight <= 0.0:
                    invalid_rejected += 1
                    continue
                if not (0.0 <= raw.label_suitability <= 1.0):
                    invalid_rejected += 1
                    continue
                active_mask = 1
                effective_weight = float(raw.sample_weight)

            digest = _compute_record_digest(raw)
            canonical_key = f"{sector_id}::{site_id}::{raw.captured_at_s:012d}::{digest[:12]}"
            sanitized.append(
                SanitizedSiteRecord(
                    canonical_key=canonical_key,
                    site_id=site_id,
                    sector_id=sector_id,
                    captured_at_s=raw.captured_at_s,
                    features=features,
                    wire_proximity_m=float(raw.wire_proximity_m),
                    dust_index=float(raw.dust_index),
                    label_suitability=float(raw.label_suitability),
                    effective_weight=effective_weight,
                    active_mask=active_mask,
                    mask_reason=mask_reason,
                    policy_epoch=int(raw.policy_epoch),
                    record_digest=digest,
                )
            )

        sanitized.sort(key=lambda r: (r.sector_id, r.site_id, r.captured_at_s, r.record_digest))
        canonical_unique = self._deduplicate_canonical(sanitized)
        representatives, reconciliations = self._reconcile_pad_reports(canonical_unique)
        deduped = representatives
        active_after = sum(1 for r in deduped if r.active_mask == 1)
        sector_counts: dict[str, int] = {}
        for rec in deduped:
            if rec.active_mask == 1:
                sector_counts[rec.sector_id] = sector_counts.get(rec.sector_id, 0) + 1

        return SanitizedSiteSlice(
            sortie_id=window.sortie_id,
            cutoff_ts_s=window.cutoff_ts_s,
            policy_epoch=window.policy_epoch,
            records=tuple(deduped),
            active_count=active_after,
            masked_count=len(deduped) - active_after,
            causal_rejected_count=causal_rejected,
            invalid_rejected_count=invalid_rejected,
            sector_counts=dict(sorted(sector_counts.items())),
            slice_digest=self._compute_slice_digest(deduped, window),
            pad_count=len(reconciliations),
            reconciliations=tuple(reconciliations),
        )

    def _classify_mask(self, raw: LandingZoneTelemetry, site_id: str) -> str:
        if raw.is_padding or _is_sentinel_site(site_id):
            return "padding_sentinel"
        if raw.obstructed:
            return "obstructed_zone"
        return ""

    def _deduplicate_canonical(
        self, sorted_records: list[SanitizedSiteRecord]
    ) -> list[SanitizedSiteRecord]:
        seen: set[str] = set()
        unique: list[SanitizedSiteRecord] = []
        for rec in sorted_records:
            if rec.canonical_key not in seen:
                seen.add(rec.canonical_key)
                unique.append(rec)
        return unique

    def _reconcile_pad_reports(
        self, sorted_records: Sequence[SanitizedSiteRecord]
    ) -> tuple[list[SanitizedSiteRecord], list[PadReconciliation]]:
        """Collapse every re-measurement report of one ``(sector, site)`` pad to one seat.

        Input must be in canonical ``(sector_id, site_id, captured_at_s, digest)``
        order.  The newest observation (latest capture time, digest tie-break) is
        the canonical representative; all reports are retained as safety facts so
        downstream policy can detect contradictory re-measurements.  The result is
        independent of the original arrival order and of micro-batch slicing.
        """
        groups: dict[tuple[str, str], list[SanitizedSiteRecord]] = {}
        for rec in sorted_records:
            groups.setdefault((rec.sector_id, rec.site_id), []).append(rec)

        representatives: list[SanitizedSiteRecord] = []
        reconciliations: list[PadReconciliation] = []
        for (sector_id, site_id), reports in groups.items():
            representative = reports[-1]
            facts = tuple(
                PadReportFact(
                    captured_at_s=rep.captured_at_s,
                    record_digest=rep.record_digest,
                    wire_proximity_m=rep.wire_proximity_m,
                    dust_index=rep.dust_index,
                    sample_weight=rep.effective_weight,
                    active_mask=rep.active_mask,
                    mask_reason=rep.mask_reason,
                    policy_epoch=rep.policy_epoch,
                )
                for rep in reports
            )
            reconciliations.append(
                PadReconciliation(
                    pad_key=f"{sector_id}::{site_id}",
                    sector_id=sector_id,
                    site_id=site_id,
                    report_count=len(reports),
                    representative_key=representative.canonical_key,
                    representative_digest=representative.record_digest,
                    status="single" if len(reports) == 1 else "remeasured",
                    facts=facts,
                )
            )
            representatives.append(representative)
        reconciliations.sort(key=lambda recon: recon.pad_key)
        return representatives, reconciliations

    def _compute_slice_digest(
        self, records: Sequence[SanitizedSiteRecord], window: SortieWindowSpec
    ) -> str:
        hasher = hashlib.sha256()
        hasher.update(f"{window.sortie_id}:{window.cutoff_ts_s}:{window.policy_epoch}".encode("utf-8"))
        for rec in records:
            if rec.active_mask == 1:
                hasher.update(rec.canonical_key.encode("utf-8"))
                hasher.update(rec.record_digest.encode("utf-8"))
        return hasher.hexdigest()[:24]

    def slice_micro_batches(
        self, site_slice: SanitizedSiteSlice, micro_batch_size: int
    ) -> list[tuple[SanitizedSiteRecord, ...]]:
        """Partition a sanitized slice into deterministic micro-batches."""
        if micro_batch_size < 1:
            raise SiteIngestionError("micro_batch_size must be >= 1")
        recs = site_slice.records
        return [
            tuple(recs[idx : idx + micro_batch_size])
            for idx in range(0, len(recs), micro_batch_size)
        ]

    def partition_by_sector(
        self, site_slice: SanitizedSiteSlice
    ) -> dict[str, tuple[SanitizedSiteRecord, ...]]:
        """Group sanitized records by sector_id in canonical sorted order."""
        grouped: dict[str, list[SanitizedSiteRecord]] = {}
        for rec in site_slice.records:
            grouped.setdefault(rec.sector_id, []).append(rec)
        return {sector: tuple(items) for sector, items in sorted(grouped.items())}
