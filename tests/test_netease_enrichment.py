"""Unit and integration tests for optional NetEase (.ncm) online metadata enrichment."""

from __future__ import annotations

import base64
import io
import json
import struct
import threading
import zlib
from typing import TYPE_CHECKING, Any

import mutagen.id3 as id3_frames
import pytest
from Crypto.Cipher import AES
from Crypto.Util.Padding import pad
from mutagen.id3 import ID3

from device_registry.data.catalog import DEFAULT_CATALOG
from iOpenPod.app.media.conversion_cache import build_conversion_cache_key
from iOpenPod.app.media.transcoding import TranscodeSettings
from iOpenPod.app.plugins.models import PluginTrackMetadata
from iOpenPod.app.plugins.netease_enrichment import (
    OnlineEnrichmentData,
    apply_enrichment_to_audio_file,
    audio_file_has_embedded_cover,
    clear_online_album_cache,
    clear_online_cover_cache,
    fetch_netease_online_enrichment,
    is_valid_http_url,
    strip_lrc_timestamps,
)
from iOpenPod.app.plugins.netease_ncm import NeteaseNcmPlugin, parse_ncm_header
from storage import HostPath

if TYPE_CHECKING:
    from pathlib import Path

_ID3: Any = ID3
_ID3_FRAMES: Any = id3_frames

_NCM_META_KEY = bytes.fromhex("2331346C6A6B5F215C5D2630553C2728")
_FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32
_FAKE_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


@pytest.fixture(autouse=True)
def _reset_online_caches() -> None:
    clear_online_cover_cache()
    clear_online_album_cache()


def _build_ncm_bytes(
    metadata: dict[str, object],
    *,
    cover: bytes = b"",
) -> bytes:
    plaintext = b"music:" + json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    encrypted = AES.new(_NCM_META_KEY, AES.MODE_ECB).encrypt(
        pad(plaintext, AES.block_size)
    )
    meta_raw = b"163 key(Don't modify):" + base64.b64encode(encrypted)
    meta_xored = bytes(byte ^ 0x63 for byte in meta_raw)
    key_data = b"\x01" * 16
    return b"".join(
        (
            b"CTENFDAM",
            b"\x00\x00",
            struct.pack("<I", len(key_data)),
            key_data,
            struct.pack("<I", len(meta_xored)),
            meta_xored,
            struct.pack("<I", zlib.crc32(meta_raw) & 0xFFFFFFFF),
            b"\x00" * 5,
            struct.pack("<I", len(cover)),
            cover,
            b"encrypted-payload",
        )
    )


def _write_minimal_mp3(path: Path) -> None:
    frame = b"\xff\xfb\x90\x00" + b"\x00" * 413
    path.write_bytes(frame * 4)


def test_parse_ncm_header_retains_music_id_and_album_pic() -> None:
    raw = _build_ncm_bytes(
        {
            "musicId": 186016,
            "albumId": 18905,
            "musicName": "晴天",
            "artist": [["周杰伦", 6452]],
            "album": "叶惠美",
            "albumPic": "https://p1.music.126.net/example/cover.jpg",
            "duration": 269000,
            "format": "flac",
        }
    )
    parsed = parse_ncm_header(io.BytesIO(raw), fallback_title="fallback")
    assert parsed.external_track_id == "186016"
    assert parsed.external_album_id == "18905"
    assert parsed.cover_url == "https://p1.music.126.net/example/cover.jpg"

    # String-encoded numeric musicId/albumId values (common in newer NetEase .ncm files)
    # must also be parsed.
    string_id_raw = _build_ncm_bytes(
        {
            "musicId": "2106374692",
            "albumId": "3084625",
            "musicName": "细雨轻声",
            "artist": [["小霞", 1192056]],
            "album": "小霞3.0",
            "duration": "293466",
            "format": "mp3",
        }
    )
    parsed_str = parse_ncm_header(io.BytesIO(string_id_raw), fallback_title="fallback")
    assert parsed_str.external_track_id == "2106374692"
    assert parsed_str.external_album_id == "3084625"
    assert parsed_str.length_ms == 293466

    # Non-HTTP schemes are rejected.
    bad_raw = _build_ncm_bytes(
        {
            "musicId": 186016,
            "musicName": "晴天",
            "albumPic": "file:///etc/passwd",
        }
    )
    parsed_bad = parse_ncm_header(io.BytesIO(bad_raw), fallback_title="fallback")
    assert parsed_bad.cover_url == ""
    assert is_valid_http_url("https://p1.music.126.net/a.jpg") is True
    assert is_valid_http_url("file:///etc/passwd") is False


def test_strip_lrc_timestamps_extracts_clean_lyrics() -> None:
    raw = "[ti:晴天]\n[00:01.00]故事的小黄花\n[00:05.25][00:10.00]从出生那年就飘着\n"
    assert strip_lrc_timestamps(raw) == "故事的小黄花\n从出生那年就飘着"


def test_fetch_netease_online_enrichment_uses_netease_and_cover() -> None:
    requested: list[str] = []

    def _mock_fetch(url: str, timeout: float, max_bytes: int) -> bytes:
        del timeout, max_bytes
        requested.append(url)
        if "api/song/detail" in url:
            return json.dumps(
                {
                    "songs": [
                        {
                            "no": 3,
                            "cd": "1",
                            "album": {
                                "publishTime": 1059609600000,  # 2003-07-31 UTC
                                "size": 11,
                                "artists": [{"name": "周杰伦"}],
                            },
                        }
                    ]
                }
            ).encode("utf-8")
        if "api/song/lyric" in url:
            return json.dumps(
                {"lrc": {"lyric": "[00:00.00]故事的小黄花\n[00:04.00]从出生那年就飘着"}}
            ).encode("utf-8")
        if url == "https://p1.music.126.net/cover.jpg":
            return _FAKE_JPEG
        raise AssertionError(f"Unexpected URL: {url}")

    meta = PluginTrackMetadata(
        title="晴天",
        artist="周杰伦",
        album="叶惠美",
        external_track_id="186016",
        cover_url="https://p1.music.126.net/cover.jpg",
    )
    enrichment = fetch_netease_online_enrichment(
        meta,
        need_cover=True,
        fetch_url=_mock_fetch,
    )
    assert enrichment.year == 2003
    assert enrichment.track_number == 3
    assert enrichment.total_tracks == 11
    assert enrichment.disc_number == 1
    assert enrichment.album_artist == "周杰伦"
    assert enrichment.lyrics == "故事的小黄花\n从出生那年就飘着"
    assert enrichment.cover_data == _FAKE_JPEG
    assert enrichment.cover_mime == "image/jpeg"
    assert not any("musicbrainz.org" in url for url in requested)


def test_fetch_netease_online_enrichment_falls_back_to_musicbrainz_and_survives_errors() -> (
    None
):
    def _mock_fetch(url: str, timeout: float, max_bytes: int) -> bytes:
        del timeout, max_bytes
        if "music.163.com" in url:
            raise TimeoutError("simulated offline")
        if "musicbrainz.org" in url:
            return json.dumps(
                {
                    "recordings": [
                        {
                            "first-release-date": "2005-11-01",
                            "releases": [
                                {
                                    "date": "2005-11-01",
                                    "artist-credit": [{"name": "Jay Chou"}],
                                    "media": [
                                        {
                                            "track-count": 12,
                                            "track": [{"number": "1"}],
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                }
            ).encode("utf-8")
        raise TimeoutError("network down")

    meta = PluginTrackMetadata(
        title="Nocturne",
        artist="Jay Chou",
        external_track_id="999",
        cover_url="https://p1.music.126.net/unreachable.jpg",
    )
    enrichment = fetch_netease_online_enrichment(
        meta,
        need_cover=True,
        fetch_url=_mock_fetch,
    )
    assert enrichment.year == 2005
    assert enrichment.track_number == 1
    assert enrichment.total_tracks == 12
    assert enrichment.album_artist == "Jay Chou"
    assert enrichment.cover_data is None


def test_apply_enrichment_writes_only_missing_tags_and_cover_in_mp3(
    tmp_path: Path,
) -> None:
    mp3_path = tmp_path / "song.mp3"
    _write_minimal_mp3(mp3_path)

    # Pre-populate year and album artist to verify they are NOT overwritten.
    existing = _ID3()
    existing.add(_ID3_FRAMES.TDRC(encoding=3, text=["2001"]))
    existing.add(_ID3_FRAMES.TPE2(encoding=3, text=["Existing Artist"]))
    existing.save(mp3_path)

    assert audio_file_has_embedded_cover(mp3_path) is False
    enrichment = OnlineEnrichmentData(
        lyrics="Line one\nLine two",
        year=2020,
        track_number=4,
        total_tracks=10,
        disc_number=1,
        album_artist="Online Artist",
        cover_data=_FAKE_PNG,
        cover_mime="image/png",
    )
    assert apply_enrichment_to_audio_file(mp3_path, enrichment) is True
    assert audio_file_has_embedded_cover(mp3_path) is True

    tags = _ID3(mp3_path)
    assert str(tags.getall("TDRC")[0]) == "2001"
    assert str(tags.getall("TPE2")[0]) == "Existing Artist"
    assert str(tags.getall("TRCK")[0]) == "4/10"
    assert tags.getall("USLT")[0].text == "Line one\nLine two"
    assert tags.getall("APIC")[0].data == _FAKE_PNG

    # Second pass with existing cover/tags must not overwrite existing cover.
    second = OnlineEnrichmentData(
        lyrics="Different lyrics",
        cover_data=_FAKE_JPEG,
        cover_mime="image/jpeg",
    )
    assert apply_enrichment_to_audio_file(mp3_path, second) is False
    assert _ID3(mp3_path).getall("APIC")[0].data == _FAKE_PNG


def test_plugin_enrich_prepared_media_is_offline_safe(tmp_path: Path) -> None:
    ncm_path = tmp_path / "offline.ncm"
    ncm_path.write_bytes(
        _build_ncm_bytes(
            {
                "musicId": 12345,
                "musicName": "Offline Song",
                "artist": [["Artist", 1]],
                "albumPic": "https://p1.music.126.net/cover.jpg",
            }
        )
    )
    mp3_path = tmp_path / "prepared.mp3"
    _write_minimal_mp3(mp3_path)

    def _always_fail(url: str, timeout: float, max_bytes: int) -> bytes:
        del url, timeout, max_bytes
        raise OSError("network unreachable")

    plugin = NeteaseNcmPlugin(http_fetcher=_always_fail)
    # Disabled returns False immediately.
    assert (
        plugin.enrich_prepared_media(
            HostPath(ncm_path),
            mp3_path,
            online_enabled=False,
            checkpoint=lambda: None,
        )
        is False
    )
    # Enabled with failing network returns False without raising.
    assert (
        plugin.enrich_prepared_media(
            HostPath(ncm_path),
            mp3_path,
            online_enabled=True,
            checkpoint=lambda: None,
        )
        is False
    )


def test_conversion_cache_key_changes_when_online_enrichment_toggles() -> None:
    profile = DEFAULT_CATALOG.profiles[0]
    settings = TranscodeSettings()
    key_off = build_conversion_cache_key(
        source_sha256="a" * 64,
        plugin_id="netease_ncm",
        profile=profile,
        settings=settings,
        encoders=frozenset({"aac"}),
        spoken_word=False,
        rockbox_metadata=False,
        normalize_tags=False,
        compute_sound_check=False,
        online_enrichment=False,
    )
    key_on = build_conversion_cache_key(
        source_sha256="a" * 64,
        plugin_id="netease_ncm",
        profile=profile,
        settings=settings,
        encoders=frozenset({"aac"}),
        spoken_word=False,
        rockbox_metadata=False,
        normalize_tags=False,
        compute_sound_check=False,
        online_enrichment=True,
    )
    assert key_off != key_on


def test_online_cover_cache_deduplicates_sequential_and_concurrent_fetches() -> None:
    cover_url = "https://p1.music.126.net/shared-album/cover.jpg"
    cover_fetch_count = 0
    count_lock = threading.Lock()
    fetch_started = threading.Event()
    allow_finish = threading.Event()

    def _mock_fetch(url: str, timeout: float, max_bytes: int) -> bytes:
        nonlocal cover_fetch_count
        del timeout, max_bytes
        if url == cover_url:
            with count_lock:
                cover_fetch_count += 1
            fetch_started.set()
            assert allow_finish.wait(timeout=5.0)
            return _FAKE_JPEG
        if "api/song/detail" in url:
            return json.dumps(
                {
                    "songs": [
                        {
                            "no": 1,
                            "album": {
                                "publishTime": 1700000000000,
                                "size": 10,
                                "artists": [{"name": "Artist"}],
                            },
                        }
                    ]
                }
            ).encode("utf-8")
        if "api/song/lyric" in url:
            return json.dumps({"lrc": {"lyric": ""}}).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    metadata = PluginTrackMetadata(
        title="Track",
        artist="Artist",
        album="Album",
        external_track_id="1001",
        cover_url=cover_url,
    )

    results: list[OnlineEnrichmentData] = []
    errors: list[BaseException] = []

    def _worker() -> None:
        try:
            results.append(
                fetch_netease_online_enrichment(
                    metadata,
                    need_cover=True,
                    fetch_url=_mock_fetch,
                )
            )
        except BaseException as error:  # pragma: no cover - test failure guard
            errors.append(error)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    assert fetch_started.wait(timeout=5.0)
    allow_finish.set()
    for thread in threads:
        thread.join(timeout=5.0)

    assert not errors
    assert len(results) == 4
    assert cover_fetch_count == 1
    for item in results:
        assert item.cover_data == _FAKE_JPEG
        assert item.cover_mime == "image/jpeg"

    # Sequential track on the same album reuses the cached cover without another download.
    next_track = fetch_netease_online_enrichment(
        metadata,
        need_cover=True,
        fetch_url=_mock_fetch,
    )
    assert cover_fetch_count == 1
    assert next_track.cover_data == _FAKE_JPEG
    assert next_track.cover_mime == "image/jpeg"


def test_online_album_cache_fetches_once_and_skips_song_detail() -> None:
    album_fetch_count = 0
    requested: list[str] = []

    def _mock_fetch(url: str, timeout: float, max_bytes: int) -> bytes:
        nonlocal album_fetch_count
        del timeout, max_bytes
        requested.append(url)
        if url == "https://music.163.com/api/v1/album/3084625":
            album_fetch_count += 1
            return json.dumps(
                {
                    "code": 200,
                    "album": {
                        "name": "醒着做梦",
                        "size": 10,
                        "publishTime": 1419264000000,  # 2014-12-22 UTC
                        "artists": [{"name": "张学友"}],
                        "picUrl": "https://p1.music.126.net/wake.jpg",
                    },
                    "songs": [
                        {"id": 29822043, "no": 1, "cd": "1", "name": "用余生去爱"},
                        {"id": 29822036, "no": 2, "cd": "1", "name": "时间有泪"},
                        {"id": 29822044, "no": 7, "cd": "1", "name": "我醒着做梦"},
                    ],
                }
            ).encode("utf-8")
        if "api/song/lyric" in url:
            return json.dumps({"lrc": {"lyric": "[00:01.00]歌词"}}).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    first = fetch_netease_online_enrichment(
        PluginTrackMetadata(
            title="用余生去爱",
            artist="张学友",
            album="醒着做梦",
            external_track_id="29822043",
            external_album_id="3084625",
        ),
        need_cover=False,
        fetch_url=_mock_fetch,
    )
    second = fetch_netease_online_enrichment(
        PluginTrackMetadata(
            title="时间有泪",
            artist="张学友",
            album="醒着做梦",
            external_track_id="29822036",
            external_album_id="3084625",
        ),
        need_cover=False,
        fetch_url=_mock_fetch,
    )
    assert album_fetch_count == 1
    assert first.year == 2014
    assert first.track_number == 1
    assert first.total_tracks == 10
    assert first.disc_number == 1
    assert first.total_discs == 1
    assert first.album_artist == "张学友"
    assert second.track_number == 2
    assert second.total_tracks == 10
    assert not any("api/song/detail" in url for url in requested)
    assert not any("musicbrainz.org" in url for url in requested)


def test_musicbrainz_fallback_matches_album_and_rejects_mismatched_live_releases() -> (
    None
):
    requested_urls: list[str] = []

    def _mock_fetch_matching(url: str, timeout: float, max_bytes: int) -> bytes:
        del timeout, max_bytes
        requested_urls.append(url)
        if "music.163.com" in url:
            return json.dumps({"code": 405, "songs": []}).encode("utf-8")
        if "musicbrainz.org" in url:
            return json.dumps(
                {
                    "recordings": [
                        {
                            "first-release-date": "2014-12-23",
                            "releases": [
                                {
                                    "title": "A CLASSIC TOUR 学友·经典世界巡回演唱会",
                                    "status": "Official",
                                    "date": "2017-01-01",
                                    "artist-credit": [{"name": "张学友"}],
                                    "media": [
                                        {
                                            "track-count": 15,
                                            "track": [{"number": "4"}],
                                        }
                                    ],
                                },
                                {
                                    "title": "醒着做梦",
                                    "status": "Official",
                                    "date": "2014-12-23",
                                    "artist-credit": [{"name": "张学友"}],
                                    "media": [
                                        {
                                            "track-count": 10,
                                            "track": [{"number": "2"}],
                                        }
                                    ],
                                },
                            ],
                        }
                    ]
                }
            ).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    matched = fetch_netease_online_enrichment(
        PluginTrackMetadata(
            title="时间有泪",
            artist="张学友",
            album="醒着做梦",
            external_track_id="29822036",
        ),
        need_cover=False,
        fetch_url=_mock_fetch_matching,
    )
    assert matched.year == 2014
    assert matched.track_number == 2
    assert matched.total_tracks == 10
    assert matched.album_artist == "张学友"
    assert any("release%3A%22" in url for url in requested_urls)

    # When MusicBrainz returns only a different album (e.g., live compilation),
    # do NOT corrupt track_number/year with that wrong album's data.
    def _mock_fetch_wrong_album_only(url: str, timeout: float, max_bytes: int) -> bytes:
        del timeout, max_bytes
        if "music.163.com" in url:
            return json.dumps({"code": 405, "songs": []}).encode("utf-8")
        if "musicbrainz.org" in url:
            return json.dumps(
                {
                    "recordings": [
                        {
                            "first-release-date": "2021-01-01",
                            "releases": [
                                {
                                    "title": "学友·经典 世界巡回演唱会 2021",
                                    "status": "Official",
                                    "date": "2021-01-01",
                                    "artist-credit": [{"name": "张学友"}],
                                    "media": [
                                        {
                                            "track-count": 17,
                                            "track": [{"number": "12"}],
                                        }
                                    ],
                                }
                            ],
                        }
                    ]
                }
            ).encode("utf-8")
        raise AssertionError(f"Unexpected URL: {url}")

    rejected = fetch_netease_online_enrichment(
        PluginTrackMetadata(
            title="我醒着做梦",
            artist="张学友",
            album="醒着做梦",
            external_track_id="29822044",
        ),
        need_cover=False,
        fetch_url=_mock_fetch_wrong_album_only,
    )
    assert rejected.year == 0
    assert rejected.track_number == 0
    assert rejected.total_tracks == 0
    assert rejected.album_artist == ""
