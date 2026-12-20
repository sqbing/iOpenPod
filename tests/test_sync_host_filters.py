"""Tests for Sync with Host date and iPod-status filters."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from PySide6.QtWidgets import QComboBox, QPushButton, QStackedWidget

from iOpenPod.app.host_media_library import HostMediaCacheStats, HostMediaLibrary
from iOpenPod.app.library_workspace import LibraryWorkspace
from iOpenPod.app.models.sync_filters import (
    HostDateFilter,
    HostSyncStatusFilter,
    matches_date_filter,
)
from iOpenPod.app.models.sync_plan_table_model import (
    SyncPlanFilterModel,
    SyncPlanTableModel,
)
from iOpenPod.app.models.sync_selection import SyncSelection
from iOpenPod.app.sync_plan import (
    SyncPlan,
    SyncPlanAction,
    SyncPlanBasis,
    SyncPlanItem,
    SyncPlanMediaKind,
)
from iOpenPod.GUI.host_library_browser import HostLibraryBrowser
from iOpenPod.GUI.pages.sync_plan_page import SyncPlanPage
from iOpenPod.GUI.presentation.artwork_provider import ArtworkPixmapProvider
from iPodDB.library import LibrarySnapshot, Track, TrackMetadata
from tests.iOpenPod.GUI.application_shell_test_support import APPLICATION, build_context

_APP = APPLICATION


def test_matches_date_filter_boundaries() -> None:
    now = datetime(2026, 12, 20, 15, 30, 0, tzinfo=UTC)
    today_midnight = int(datetime(2026, 12, 20, 0, 0, 0, tzinfo=UTC).timestamp())
    yesterday = int(datetime(2026, 12, 19, 23, 59, 59, tzinfo=UTC).timestamp())
    six_days_ago = int(datetime(2026, 12, 14, 0, 0, 0, tzinfo=UTC).timestamp())
    eight_days_ago = int(datetime(2026, 12, 12, 12, 0, 0, tzinfo=UTC).timestamp())
    twenty_nine_days_ago = int(datetime(2026, 11, 21, 0, 0, 0, tzinfo=UTC).timestamp())
    forty_days_ago = int(datetime(2026, 11, 10, 0, 0, 0, tzinfo=UTC).timestamp())

    assert matches_date_filter(0, HostDateFilter.ALL, now=now) is True
    assert matches_date_filter(0, HostDateFilter.TODAY, now=now) is False
    assert matches_date_filter(today_midnight, HostDateFilter.TODAY, now=now) is True
    assert matches_date_filter(yesterday, HostDateFilter.TODAY, now=now) is False

    assert (
        matches_date_filter(six_days_ago, HostDateFilter.LAST_7_DAYS, now=now) is True
    )
    assert (
        matches_date_filter(eight_days_ago, HostDateFilter.LAST_7_DAYS, now=now)
        is False
    )

    assert (
        matches_date_filter(twenty_nine_days_ago, HostDateFilter.LAST_30_DAYS, now=now)
        is True
    )
    assert (
        matches_date_filter(forty_days_ago, HostDateFilter.LAST_30_DAYS, now=now)
        is False
    )


def test_sync_plan_filter_model_and_page_date_filter() -> None:
    now_ns = int(datetime.now().astimezone().timestamp()) * 1_000_000_000
    old_ns = (
        int((datetime.now().astimezone() - timedelta(days=45)).timestamp())
        * 1_000_000_000
    )

    plan = SyncPlan(
        items=(
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_ONLY,
                name="Today Track",
                host_path="/music/today.mp3",
                host_modified_ns=now_ns,
            ),
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_ONLY,
                name="Old Track",
                host_path="/music/old.mp3",
                host_modified_ns=old_ns,
            ),
            SyncPlanItem(
                action=SyncPlanAction.REMOVE,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.IPOD_ONLY,
                name="iPod Only Track",
                ipod_path="F00/OLD.mp3",
                ipod_id=99,
            ),
        )
    )

    table_model = SyncPlanTableModel()
    table_model.replace_plan(plan)
    proxy = SyncPlanFilterModel()
    proxy.setSourceModel(table_model)
    assert proxy.rowCount() == 3

    proxy.set_date_filter(HostDateFilter.TODAY)
    assert proxy.rowCount() == 1

    proxy.set_date_filter(HostDateFilter.ALL)
    assert proxy.rowCount() == 3

    page = SyncPlanPage()
    try:
        page.load_plan(plan)
        assert page.proxy.rowCount() == 3

        today_idx = page._date_filter.findData(HostDateFilter.TODAY.value)
        assert today_idx >= 0
        page._date_filter.setCurrentIndex(today_idx)
        assert page.proxy.rowCount() == 1

        page.clear_plan()
        assert page._date_filter.currentData() == HostDateFilter.ALL.value
    finally:
        page.deleteLater()


def test_host_library_browser_filters_by_status_and_date() -> None:
    context = build_context()
    settings_service = context.settings
    now_sec = int(datetime.now().astimezone().timestamp())
    old_sec = int((datetime.now().astimezone() - timedelta(days=45)).timestamp())

    t_today_new = Track(
        track_id=1,
        title="Today New",
        artist="Artist",
        album="Album",
        length_ms=180_000,
        metadata=TrackMetadata(
            location="/music/today_new.mp3",
            last_modified=now_sec,
        ),
    )
    t_old_new = Track(
        track_id=2,
        title="Old New",
        artist="Artist",
        album="Album",
        length_ms=180_000,
        metadata=TrackMetadata(
            location="/music/old_new.mp3",
            last_modified=old_sec,
        ),
    )
    t_today_on_ipod = Track(
        track_id=3,
        title="Today On iPod",
        artist="Artist",
        album="Album",
        length_ms=180_000,
        metadata=TrackMetadata(
            location="/music/today_on_ipod.mp3",
            last_modified=now_sec,
        ),
    )
    from iPodDB.library import (
        Photo,
        PhotoLibrary,
        PhotoRepresentation,
        PhotoRepresentationKind,
    )

    p_new = Photo(
        photo_id=101,
        representations=(
            PhotoRepresentation(
                PhotoRepresentationKind.FULL_RESOLUTION,
                0,
                "/music/track-27937990.jpg",
                0,
                100,
                10,
                10,
            ),
        ),
    )
    p_on_ipod = Photo(
        photo_id=102,
        representations=(
            PhotoRepresentation(
                PhotoRepresentationKind.FULL_RESOLUTION,
                0,
                "/photos/kept.jpg",
                0,
                100,
                10,
                10,
            ),
        ),
    )
    snapshot = LibrarySnapshot(
        tracks=(t_today_new, t_old_new, t_today_on_ipod),
        photos=PhotoLibrary(photos=(p_new, p_on_ipod)),
    )
    library = HostMediaLibrary(
        snapshot=snapshot,
        sources=(),
        issues=(),
        cache=HostMediaCacheStats(),
    )
    comparison = SyncPlan(
        items=(
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_ONLY,
                name="Today New",
                host_path="/music/today_new.mp3",
                host_modified_ns=now_sec * 1_000_000_000,
            ),
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_ONLY,
                name="Old New",
                host_path="/music/old_new.mp3",
                host_modified_ns=old_sec * 1_000_000_000,
            ),
            SyncPlanItem(
                action=SyncPlanAction.UNCHANGED,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_FACTS_MATCH,
                name="Today On iPod",
                host_path="/music/today_on_ipod.mp3",
                host_modified_ns=now_sec * 1_000_000_000,
                ipod_path="F00/ONIPOD.mp3",
                ipod_id=30,
            ),
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.PHOTO,
                basis=SyncPlanBasis.HOST_ONLY,
                name="track-27937990.jpg",
                host_path="/music/track-27937990.jpg",
                host_modified_ns=now_sec * 1_000_000_000,
            ),
            SyncPlanItem(
                action=SyncPlanAction.UNCHANGED,
                media_kind=SyncPlanMediaKind.PHOTO,
                basis=SyncPlanBasis.HOST_FACTS_MATCH,
                name="kept.jpg",
                host_path="/photos/kept.jpg",
                host_modified_ns=old_sec * 1_000_000_000,
                ipod_path="Photos/kept.jpg",
                ipod_id=40,
            ),
        )
    )

    selection = SyncSelection()
    selection.reset(library, comparison)
    stack = QStackedWidget()
    workspace = LibraryWorkspace()
    artwork_provider = ArtworkPixmapProvider(context.artwork_controller)
    browser = HostLibraryBrowser(
        settings_service,
        context.theme_manager,
        artwork_provider,
        workspace,
        stack,
        selection=selection,
    )
    try:
        browser.load(library)
        assert browser.track_model.rowCount() == 3

        shown, total = browser.set_filters(
            HostDateFilter.ALL, HostSyncStatusFilter.CAN_ADD
        )
        assert (shown, total) == (2, 3)
        assert browser.track_model.rowCount() == 2

        shown, total = browser.set_filters(
            HostDateFilter.TODAY, HostSyncStatusFilter.ALL
        )
        assert (shown, total) == (2, 3)
        assert browser.track_model.rowCount() == 2

        shown, total = browser.set_filters(
            HostDateFilter.TODAY, HostSyncStatusFilter.CAN_ADD
        )
        assert (shown, total) == (1, 3)
        assert browser.track_model.rowCount() == 1
        assert browser.filtered_track_ids() == (1,)

        # Start with all tracks selected (as in default Sync with Host), then
        # selecting only shown tracks keeps already-on-iPod tracks checked (no removal)
        # and unchecks hidden non-iPod tracks so only the filtered track is added.
        selection.set_all_host_media_checked(True)
        assert selection.select_only_host_tracks(
            browser.filtered_track_ids(), keep_on_ipod=True
        )
        add_items = [
            item
            for item in selection.selected_plan.items
            if item.action is SyncPlanAction.ADD
        ]
        remove_items = [
            item
            for item in selection.selected_plan.items
            if item.action is SyncPlanAction.REMOVE
        ]
        assert [item.name for item in add_items] == ["Today New"]
        assert remove_items == []

        shown, total = browser.set_filters(
            HostDateFilter.ALL, HostSyncStatusFilter.ON_IPOD
        )
        assert (shown, total) == (1, 3)
        assert browser.track_model.rowCount() == 1
    finally:
        browser.shutdown()
        artwork_provider.shutdown()
        stack.deleteLater()


def test_sync_plan_page_select_only_shown_button() -> None:
    now_ns = int(datetime.now().astimezone().timestamp() * 1_000_000_000)
    old_ns = int(
        (datetime.now().astimezone() - timedelta(days=45)).timestamp() * 1_000_000_000
    )
    t_today = Track(
        track_id=1,
        title="Today Track",
        artist="Artist",
        album="Album",
        length_ms=180_000,
        metadata=TrackMetadata(
            location="/music/today.mp3",
            last_modified=now_ns // 1_000_000_000,
        ),
    )
    t_old = Track(
        track_id=2,
        title="Old Track",
        artist="Artist",
        album="Album",
        length_ms=180_000,
        metadata=TrackMetadata(
            location="/music/old.mp3",
            last_modified=old_ns // 1_000_000_000,
        ),
    )
    library = HostMediaLibrary(
        snapshot=LibrarySnapshot(tracks=(t_today, t_old)),
        sources=(),
        issues=(),
        cache=HostMediaCacheStats(),
    )
    comparison = SyncPlan(
        items=(
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_ONLY,
                name="Today Track",
                host_path="/music/today.mp3",
                host_modified_ns=now_ns,
            ),
            SyncPlanItem(
                action=SyncPlanAction.ADD,
                media_kind=SyncPlanMediaKind.TRACK,
                basis=SyncPlanBasis.HOST_ONLY,
                name="Old Track",
                host_path="/music/old.mp3",
                host_modified_ns=old_ns,
            ),
        )
    )
    selection = SyncSelection()
    selection.reset(library, comparison)
    selection.set_all_host_media_checked(True)
    page = SyncPlanPage()
    try:
        page.load_review(selection)
        assert selection.selected_plan.change_count == 2

        date_combo = page.findChild(QComboBox, "syncPlanDateFilter")
        assert date_combo is not None
        date_combo.setCurrentIndex(date_combo.findData(HostDateFilter.TODAY.value))
        assert page.proxy.rowCount() == 1

        only_shown_btn = page.review_actions.findChild(
            QPushButton, "syncReviewSelectOnlyShown"
        )
        assert only_shown_btn is not None
        only_shown_btn.click()

        assert [item.name for item in selection.selected_plan.items] == ["Today Track"]
    finally:
        page.deleteLater()
