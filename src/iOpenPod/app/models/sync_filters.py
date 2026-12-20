"""Typed date and sync-status filters for Host Sync selection and review."""

from __future__ import annotations

from datetime import datetime, timedelta
from enum import StrEnum


class HostDateFilter(StrEnum):
    """Filter Host media by its filesystem modification date in local time."""

    ALL = "all"
    TODAY = "today"
    LAST_7_DAYS = "last_7_days"
    LAST_30_DAYS = "last_30_days"


class HostSyncStatusFilter(StrEnum):
    """Filter Host media by whether it is already matched on the Active iPod."""

    ALL = "all"
    CAN_ADD = "can_add"
    ON_IPOD = "on_ipod"


def date_filter_cutoff_timestamp(
    date_filter: HostDateFilter,
    *,
    now: datetime | None = None,
) -> int | None:
    """Return inclusive Unix-seconds lower bound for a date filter, or None for ALL."""
    if date_filter is HostDateFilter.ALL:
        return None
    current = datetime.now().astimezone() if now is None else now
    day_start = current.replace(hour=0, minute=0, second=0, microsecond=0)
    if date_filter is HostDateFilter.TODAY:
        cutoff = day_start
    elif date_filter is HostDateFilter.LAST_7_DAYS:
        cutoff = day_start - timedelta(days=6)
    else:
        cutoff = day_start - timedelta(days=29)
    return int(cutoff.timestamp())


def matches_date_filter(
    timestamp_seconds: int,
    date_filter: HostDateFilter,
    *,
    now: datetime | None = None,
) -> bool:
    """Return true when a Unix-seconds timestamp satisfies the chosen date filter."""
    cutoff = date_filter_cutoff_timestamp(date_filter, now=now)
    if cutoff is None:
        return True
    if timestamp_seconds <= 0:
        return False
    return timestamp_seconds >= cutoff


__all__ = [
    "HostDateFilter",
    "HostSyncStatusFilter",
    "date_filter_cutoff_timestamp",
    "matches_date_filter",
]
