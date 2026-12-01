"""
YouTube Music (Anonymous) music provider for Music Assistant.

Mirrors the approach of the noize app (anandssm/noize): unauthenticated InnerTube access
via `ytmusicapi` for metadata, plus `yt-dlp` to resolve bestaudio stream URLs just in time.
No cookies, no OAuth, no Premium.

Library sync is intentionally not implemented — anonymous access has no concept of
"my library". Users keep their favorites in Music Assistant's own library layer.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import time
from collections.abc import AsyncGenerator, Sequence
from contextlib import suppress
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlparse

import aiohttp
from music_assistant_models.player import PlaybackState

from music_assistant_models.config_entries import ConfigEntry, ConfigValueOption
from music_assistant_models.enums import (
    ConfigEntryType,
    ContentType,
    MediaType,
    ProviderFeature,
    StreamType,
)
from music_assistant_models.errors import MediaNotFoundError
from music_assistant_models.media_items import (
    Album,
    Artist,
    AudioFormat,
    BrowseFolder,
    ItemMapping,
    MediaItemType,
    Playlist,
    RecommendationFolder,
    SearchResults,
    Track,
    UniqueList,
)
from music_assistant_models.streamdetails import StreamDetails

from music_assistant.models.music_provider import MusicProvider

from .constants import (
    CONF_AUDIO_QUALITY,
    CONF_COUNTRY,
    CONF_LANGUAGE,
    CONF_PO_TOKEN_SERVER_URL,
    CONF_YTDLP_AUTO_UPDATE,
    DEFAULT_PO_TOKEN_SERVER_URL,
    DEFAULT_STREAM_URL_EXPIRATION,
)
from .helpers import (
    YTMSearchFilter,
    discover_working_client,
    extract_stream_format,
    installed_ytdlp_version,
    pypi_latest_version,
    stream_in_chunks,
    ytm_get_album,
    ytm_get_artist,
    ytm_get_artist_albums,
    ytm_get_home,
    ytm_get_mood_categories,
    ytm_get_playlist,
    ytm_get_track,
    ytm_get_watch_playlist,
    ytm_search,
)
from .parsers import (
    parse_album,
    parse_artist,
    parse_playlist,
    parse_track,
)

if TYPE_CHECKING:
    from music_assistant_models.config_entries import ProviderConfig
    from music_assistant_models.provider import ProviderManifest

    from music_assistant.mass import MusicAssistant
    from music_assistant.models import ProviderInstanceType


SUPPORTED_FEATURES = {
    ProviderFeature.BROWSE,
    ProviderFeature.SEARCH,
    ProviderFeature.RECOMMENDATIONS,
    ProviderFeature.ARTIST_ALBUMS,
    ProviderFeature.ARTIST_TOPTRACKS,
    ProviderFeature.SIMILAR_TRACKS,
}

_LOGGER = logging.getLogger(__name__)


async def setup(
    mass: MusicAssistant, manifest: ProviderManifest, config: ProviderConfig
) -> ProviderInstanceType:
    """Initialise the anonymous YouTube Music provider."""
    return YTMusicAnonymous(mass, manifest, config, SUPPORTED_FEATURES)


class YTMusicAnonymous(MusicProvider):
    """YouTube Music provider that mirrors the noize app — no account required."""

    # Learned at boot by the background probe; prepended to the extraction
    # cascade so new/better clients (released in later yt-dlp versions) auto-
    # win without a code change. ``None`` = probe hasn't run yet or every
    # candidate failed, in which case the hardcoded cascade in helpers runs.
    _preferred_client: str | None = None
    _client_probe_task: asyncio.Task[None] | None = None
    _ytdlp_updater_task: asyncio.Task[None] | None = None

    # How often to re-probe for a working player_client. Short enough to notice
    # a CDN change within a day without being chatty with googlevideo.
    _CLIENT_PROBE_INTERVAL_S = 6 * 60 * 60
    # Daily yt-dlp PyPI check; the probe already catches a stale client within
    # 6h so daily is fine for the heavier upgrade+restart path.
    _YTDLP_UPDATE_INTERVAL_S = 24 * 60 * 60
    # How long to wait for an idle moment once an upgrade is pending before
    # giving up this cycle. Prevents a stuck-restart loop if someone leaves a
    # radio station playing 24/7; the next day's cycle tries again.
    _YTDLP_IDLE_TIMEOUT_S = 6 * 60 * 60

    @property
    def is_streaming_provider(self) -> bool:
        return True

    @property
    def language(self) -> str:
        return str(self.config.get_value(CONF_LANGUAGE) or "en")

    @property
    def country(self) -> str:
        return str(self.config.get_value(CONF_COUNTRY) or "US")

    @property
    def quality(self) -> str:
        return str(self.config.get_value(CONF_AUDIO_QUALITY) or "best")

    @property
    def po_token_server_url(self) -> str:
        # Empty string disables the PO-token path; coerce None/"" to None for the helper.
        value = (self.config.get_value(CONF_PO_TOKEN_SERVER_URL) or "").strip()
        return value or ""

    @property
    def ytdlp_auto_update(self) -> bool:
        return bool(self.config.get_value(CONF_YTDLP_AUTO_UPDATE))

    async def get_config_entries(self) -> tuple[ConfigEntry, ...]:
        return (
            ConfigEntry(
                key=CONF_LANGUAGE,
                type=ConfigEntryType.STRING,
                default_value="en",
                required=True,
                description=(
                    "Two-letter language code used for the YouTube Music catalog "
                    "(e.g. 'en', 'de', 'fr')."
                ),
            ),
            ConfigEntry(
                key=CONF_COUNTRY,
                type=ConfigEntryType.STRING,
                default_value="US",
                required=True,
                description=(
                    "Two-letter country code shaping regional charts and trending. "
                    "Currently informational only — YouTube Music derives the region "
                    "from the IP address of the request."
                ),
                advanced=True,
            ),
            ConfigEntry(
                key=CONF_AUDIO_QUALITY,
                type=ConfigEntryType.STRING,
                default_value="best",
                required=True,
                options=[
                    ConfigValueOption("best", "Best (default)"),
                    ConfigValueOption("medium", "Medium (<=128 kbps)"),
                    ConfigValueOption("low", "Low (worst audio)"),
                ],
                description=(
                    "Audio quality ceiling. Anonymous access caps around 128 kbps opus/m4a "
                    "regardless of this setting; the lower options exist for metered "
                    "connections."
                ),
            ),
            ConfigEntry(
                key=CONF_PO_TOKEN_SERVER_URL,
                type=ConfigEntryType.STRING,
                default_value=DEFAULT_PO_TOKEN_SERVER_URL,
                required=False,
                description=(
                    "URL of a bgutil-ytdlp-pot-provider server. The upstream Music "
                    "Assistant addon repo ships one as \"YouTube Music PO Token "
                    "Generator\"; install and start it, then leave this at the "
                    "default (both add-ons share host_network). Without a PO token "
                    "server, YouTube only returns image-only formats for most "
                    "tracks and playback will fail."
                ),
            ),
            ConfigEntry(
                key=CONF_YTDLP_AUTO_UPDATE,
                type=ConfigEntryType.BOOLEAN,
                default_value=True,
                required=False,
                label="Auto-update yt-dlp daily",
                description=(
                    "Check PyPI once a day and upgrade yt-dlp to the latest stable "
                    "release when no player is active. Google rotates YouTube's "
                    "anti-abuse client fingerprints every few weeks and yt-dlp's "
                    "fix lands shortly after — this closes the gap without a "
                    "manual pin bump. Turn off if you ever need to pin to the "
                    "currently-installed version (e.g. to work around a bad "
                    "release while yt-dlp lands a follow-up)."
                ),
            ),
        )

    # ---------- search / browse ----------

    async def search(
        self, search_query: str, media_types: list[MediaType], limit: int = 5
    ) -> SearchResults:
        results = SearchResults()
        # ytmusicapi only accepts a single filter per call; search once per type we care about.
        filter_map: dict[MediaType, YTMSearchFilter] = {
            MediaType.ARTIST: "artists",
            MediaType.ALBUM: "albums",
            MediaType.TRACK: "songs",
            MediaType.PLAYLIST: "playlists",
        }
        parsed_artists: list[Artist | ItemMapping] = []
        parsed_albums: list[Album | ItemMapping] = []
        parsed_tracks: list[Track | ItemMapping] = []
        parsed_playlists: list[Playlist | ItemMapping] = []

        for mt in media_types:
            ytm_filter = filter_map.get(mt)
            if not ytm_filter:
                continue
            raw = await ytm_search(search_query, self.language, ytm_filter=ytm_filter, limit=limit)
            for item in raw:
                rtype = item.get("resultType")
                try:
                    if rtype == "artist" and mt == MediaType.ARTIST:
                        parsed_artists.append(parse_artist(self.instance_id, self.domain, item))
                    elif rtype == "album" and mt == MediaType.ALBUM:
                        parsed_albums.append(parse_album(self.instance_id, self.domain, item))
                    elif rtype == "song" and mt == MediaType.TRACK:
                        parsed_tracks.append(parse_track(self.instance_id, self.domain, item))
                    elif rtype == "playlist" and mt == MediaType.PLAYLIST:
                        parsed_playlists.append(parse_playlist(self.instance_id, self.domain, item))
                except ValueError as err:
                    self.logger.debug("Skipping unparseable %s result: %s", rtype, err)

        results.artists = parsed_artists
        results.albums = parsed_albums
        results.tracks = parsed_tracks
        results.playlists = parsed_playlists
        return results

    async def browse(self, path: str) -> Sequence[MediaItemType | ItemMapping | BrowseFolder]:
        """Browse into the home feed sections and mood categories."""
        # path shape: "<domain>://" (root) | "<domain>://home" | "<domain>://moods"
        prefix = f"{self.instance_id}://"
        sub = path[len(prefix):] if path.startswith(prefix) else ""

        if sub in ("", "/"):
            return [
                BrowseFolder(
                    item_id="home",
                    provider=self.instance_id,
                    name="Home",
                    translation_key="browse.home",
                    path=f"{prefix}home",
                ),
                BrowseFolder(
                    item_id="moods",
                    provider=self.instance_id,
                    name="Moods & Genres",
                    translation_key="browse.moods",
                    path=f"{prefix}moods",
                ),
            ]
        if sub == "home":
            return await self._home_as_browse_folders(prefix)
        if sub == "moods":
            return await self._moods_as_browse_folders(prefix)
        return []

    async def _home_as_browse_folders(self, prefix: str) -> list[BrowseFolder]:
        sections = await ytm_get_home(self.language, limit=5)
        out: list[BrowseFolder] = []
        for i, section in enumerate(sections):
            title = section.get("title") or f"Section {i + 1}"
            out.append(
                BrowseFolder(
                    item_id=f"home_{i}",
                    provider=self.instance_id,
                    name=title,
                    path=f"{prefix}home_{i}",
                )
            )
        return out

    async def _moods_as_browse_folders(self, prefix: str) -> list[BrowseFolder]:
        categories = await ytm_get_mood_categories(self.language)
        out: list[BrowseFolder] = []
        for group, items in categories.items():
            for item in items:
                out.append(
                    BrowseFolder(
                        item_id=item.get("params", item.get("title", "")),
                        provider=self.instance_id,
                        name=f"{group}: {item.get('title', '')}",
                        path=f"{prefix}mood_{item.get('params', '')}",
                    )
                )
        return out

    # ---------- recommendations ----------

    async def get_recommendations(self) -> list[RecommendationFolder]:
        # Row descriptors only; items fetched on demand via get_recommendation_items.
        home = await ytm_get_home(self.language, limit=1)
        folders: list[RecommendationFolder] = []
        for section in home:
            title = section.get("title")
            if not title:
                continue
            folders.append(
                RecommendationFolder(
                    item_id=f"{self.instance_id}_{title}",
                    provider=self.instance_id,
                    name=title,
                    icon="mdi:playlist-music",
                )
            )
        return folders

    async def get_recommendation_items(
        self, item_id: str
    ) -> UniqueList[MediaItemType | ItemMapping | BrowseFolder]:
        home = await ytm_get_home(self.language, limit=5)
        prefix = f"{self.instance_id}_"
        wanted_title = item_id[len(prefix):] if item_id.startswith(prefix) else item_id
        for section in home:
            if section.get("title") != wanted_title:
                continue
            return UniqueList(self._parse_home_section_items(section))
        return UniqueList()

    def _parse_home_section_items(
        self, section: dict
    ) -> list[MediaItemType | ItemMapping | BrowseFolder]:
        out: list[MediaItemType | ItemMapping | BrowseFolder] = []
        for item in section.get("contents", []):
            try:
                if item.get("videoId"):
                    out.append(parse_track(self.instance_id, self.domain, item))
                elif item.get("playlistId") or (
                    item.get("resultType") == "playlist"
                ):
                    out.append(parse_playlist(self.instance_id, self.domain, item))
                elif item.get("browseId") and item.get("type") in ("Album", "Single", "EP"):
                    out.append(parse_album(self.instance_id, self.domain, item))
                elif item.get("browseId"):
                    out.append(parse_artist(self.instance_id, self.domain, item))
            except ValueError as err:
                self.logger.debug("Skipping home item: %s", err)
        return out

    # ---------- item lookups ----------

    async def get_artist(self, prov_artist_id: str) -> Artist:
        raw = await ytm_get_artist(prov_artist_id, self.language)
        return parse_artist(self.instance_id, self.domain, raw)

    async def get_artist_albums(self, prov_artist_id: str) -> list[Album]:
        raw = await ytm_get_artist_albums(prov_artist_id, self.language)
        out: list[Album] = []
        for album_obj in raw:
            try:
                out.append(parse_album(self.instance_id, self.domain, album_obj))
            except ValueError:
                continue
        return out

    async def get_artist_toptracks(self, prov_artist_id: str) -> list[Track]:
        raw = await ytm_get_artist(prov_artist_id, self.language)
        songs = (raw.get("songs") or {}).get("results") or []
        out: list[Track] = []
        for song in songs:
            try:
                out.append(parse_track(self.instance_id, self.domain, song))
            except ValueError:
                continue
        return out

    async def get_album(self, prov_album_id: str) -> Album:
        raw = await ytm_get_album(prov_album_id, self.language)
        return parse_album(self.instance_id, self.domain, raw, album_id=prov_album_id)

    async def get_album_tracks(self, prov_album_id: str) -> list[Track]:
        raw = await ytm_get_album(prov_album_id, self.language)
        out: list[Track] = []
        for i, track_obj in enumerate(raw.get("tracks") or [], start=1):
            try:
                out.append(parse_track(self.instance_id, self.domain, track_obj, track_number=i))
            except ValueError:
                continue
        return out

    async def get_track(self, prov_track_id: str) -> Track:
        raw = await ytm_get_track(prov_track_id, self.language)
        if raw is None:
            raise MediaNotFoundError(f"Track {prov_track_id} not found on YouTube Music")
        return parse_track(self.instance_id, self.domain, raw)

    async def get_playlist(self, prov_playlist_id: str) -> Playlist:
        raw = await ytm_get_playlist(prov_playlist_id, self.language, limit=0)
        return parse_playlist(self.instance_id, self.domain, raw)

    async def get_playlist_tracks(self, prov_playlist_id: str, page: int = 0) -> list[Track]:
        # ytmusicapi has no page concept — fetch everything on page 0, nothing on later pages.
        if page > 0:
            return []
        raw = await ytm_get_playlist(prov_playlist_id, self.language, limit=None)
        out: list[Track] = []
        for i, track_obj in enumerate(raw.get("tracks") or [], start=1):
            try:
                parsed = parse_track(self.instance_id, self.domain, track_obj, track_number=i)
                parsed.position = i
                out.append(parsed)
            except ValueError:
                continue
        return out

    async def get_similar_tracks(self, prov_track_id: str, limit: int = 25) -> list[Track]:
        raw = await ytm_get_watch_playlist(prov_track_id, self.language, limit=limit)
        tracks_raw = raw.get("tracks") or []
        out: list[Track] = []
        for t in tracks_raw[1:]:  # first entry is the seed track itself
            # watch_playlist uses "thumbnail" (singular) and "length" instead of "duration"
            if "thumbnail" in t and "thumbnails" not in t:
                t["thumbnails"] = t.pop("thumbnail")
            if "length" in t and "duration" not in t:
                t["duration"] = t["length"]
            try:
                out.append(parse_track(self.instance_id, self.domain, t))
            except ValueError:
                continue
            if len(out) >= limit:
                break
        return out

    # ---------- lifecycle ----------

    async def loaded_in_mass(self) -> None:
        """Start the background ``player_client`` probe once MA finishes loading us.

        The probe discovers which of yt-dlp's ``INNERTUBE_CLIENTS`` is currently
        accepted by googlevideo's CDN for a plain open-ended Range GET. We seed
        :attr:`_preferred_client` with it so the first user playback already uses
        a working client. Re-runs every :data:`_CLIENT_PROBE_INTERVAL_S` seconds.
        """

        async def _probe_loop() -> None:
            while True:
                try:
                    picked = await discover_working_client(
                        self.po_token_server_url or None,
                        quality=self.quality,
                        logger=self.logger,
                    )
                    if picked:
                        self._preferred_client = picked
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001 — a probe failure must never kill the provider
                    self.logger.exception("player_client probe failed; keeping the hardcoded cascade")
                await asyncio.sleep(self._CLIENT_PROBE_INTERVAL_S)

        self._client_probe_task = asyncio.create_task(
            _probe_loop(), name=f"ytmusic_anon.{self.instance_id}.client_probe"
        )
        self._ytdlp_updater_task = asyncio.create_task(
            self._ytdlp_updater(),
            name=f"ytmusic_anon.{self.instance_id}.ytdlp_updater",
        )

    async def unload(self, is_removed: bool = False) -> None:
        for task in (self._client_probe_task, self._ytdlp_updater_task):
            if task and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    # ---------- yt-dlp auto-update ----------

    def _any_player_playing(self) -> bool:
        """Return True if any registered player is in ``PLAYING`` state.

        ``PAUSED`` and ``IDLE`` both count as idle for the updater: a paused
        queue isn't holding open an audio session with us, and a restart
        resumes the queue from the current track on the player's end.
        """
        for player in self.mass.players.iter_players():
            if player.playback_state == PlaybackState.PLAYING:
                return True
        return False

    async def _wait_until_idle(self, timeout_s: float) -> bool:
        """Poll until no player is playing, or timeout. Returns True on idle."""
        deadline = asyncio.get_running_loop().time() + timeout_s
        while asyncio.get_running_loop().time() < deadline:
            if not self._any_player_playing():
                return True
            await asyncio.sleep(60)
        return False

    async def _request_supervisor_restart(self) -> bool:
        """Ask HA Supervisor to restart this add-on. Returns True on 2xx.

        The add-on container exposes ``SUPERVISOR_TOKEN`` and reaches the
        Supervisor at ``http://supervisor``. ``addons/self/restart`` is the
        documented path and respects running-queue state on the HA side; the
        caller is expected to have gated it on :meth:`_any_player_playing`
        already.
        """
        token = os.environ.get("SUPERVISOR_TOKEN")
        if not token:
            self.logger.warning(
                "yt-dlp upgraded but SUPERVISOR_TOKEN is unset; a human needs "
                "to restart Music Assistant to load the new version"
            )
            return False
        try:
            async with self.mass.http_session.post(
                "http://supervisor/addons/self/restart",
                headers={"Authorization": f"Bearer {token}"},
                timeout=aiohttp.ClientTimeout(total=30),
            ) as resp:
                if 200 <= resp.status < 300:
                    return True
                body = (await resp.text())[:500]
                self.logger.warning(
                    "Supervisor restart request returned HTTP %s: %s",
                    resp.status,
                    body,
                )
                return False
        except (aiohttp.ClientError, asyncio.TimeoutError) as err:
            self.logger.warning("Supervisor restart request failed: %s", err)
            return False

    def _run_uv_upgrade(self) -> tuple[bool, str]:
        """Blocking ``uv pip install --upgrade yt-dlp``. Returns (ok, output)."""
        # Match the installer plugin's resolution of uv — the same venv ships it.
        uv = "/app/venv/bin/uv"
        if not os.path.exists(uv):
            return False, f"uv not found at {uv}"
        try:
            result = subprocess.run(  # noqa: S603 — fixed arg list, no shell
                [uv, "pip", "install", "--upgrade", "--python", sys.executable, "yt-dlp"],
                check=True,
                capture_output=True,
                text=True,
                timeout=300,
            )
            return True, result.stdout + result.stderr
        except subprocess.CalledProcessError as err:
            return False, f"returncode {err.returncode}; stderr: {err.stderr}"
        except subprocess.TimeoutExpired:
            return False, "uv pip install timed out after 300s"

    async def _ytdlp_updater(self) -> None:
        """Daily: check PyPI, upgrade yt-dlp when a newer release is out, restart.

        The restart is gated on idle so a playlist in progress is never
        interrupted. On a day where idle never arrives within the timeout, the
        upgrade simply happens tomorrow (or whenever playback stops).
        """
        while True:
            try:
                await asyncio.sleep(self._YTDLP_UPDATE_INTERVAL_S)
                if not self.ytdlp_auto_update:
                    continue
                installed = installed_ytdlp_version()
                latest = await pypi_latest_version(self.mass.http_session, "yt-dlp")
                if not installed or not latest:
                    self.logger.debug(
                        "yt-dlp updater: skipped (installed=%r, latest=%r)",
                        installed,
                        latest,
                    )
                    continue
                if latest == installed:
                    self.logger.debug("yt-dlp updater: already on latest (%s)", installed)
                    continue
                self.logger.info(
                    "yt-dlp %s available; running on %s; waiting for idle to upgrade",
                    latest,
                    installed,
                )
                if not await self._wait_until_idle(self._YTDLP_IDLE_TIMEOUT_S):
                    self.logger.info(
                        "yt-dlp updater: idle window never arrived; will retry "
                        "on next cycle"
                    )
                    continue
                ok, output = await asyncio.to_thread(self._run_uv_upgrade)
                if not ok:
                    self.logger.warning("yt-dlp upgrade failed: %s", output)
                    continue
                # yt-dlp is already imported; the new code only takes effect
                # after the process restarts.
                self.logger.info(
                    "yt-dlp upgraded; requesting Supervisor restart to activate "
                    "the new version"
                )
                await self._request_supervisor_restart()
                # If the restart is honored, the task is cancelled with the
                # provider; otherwise fall through and try again tomorrow.
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 — updater failures must never kill the provider
                self.logger.exception("yt-dlp updater cycle failed")

    # ---------- streaming ----------

    async def get_stream_details(self, item_id: str, media_type: MediaType) -> StreamDetails:
        """Resolve the bestaudio format for the given videoId.

        Returns a ``StreamType.CUSTOM`` StreamDetails — ``get_audio_stream`` paginates
        the resolved URL with bounded ``Range`` requests so googlevideo's CDN quirks
        (open-ended-Range 403s, URL expiry, mid-stream client lockouts) are handled
        in-provider instead of ending the queue item.
        """
        fmt = await extract_stream_format(
            item_id,
            quality=self.quality,
            po_token_server_url=self.po_token_server_url or None,
            prefer_client=self._preferred_client,
        )
        url = fmt["url"]

        expiration = DEFAULT_STREAM_URL_EXPIRATION
        if parsed := parse_qs(urlparse(url).query):
            if expire_ts := parsed.get("expire", [None])[0]:
                try:
                    expiration = max(60, int(expire_ts) - int(time.time()))
                except ValueError:
                    pass

        audio_format = AudioFormat(
            content_type=ContentType.try_parse(fmt.get("audio_ext") or "unknown"),
        )
        if (channels := fmt.get("audio_channels")) and str(channels).isdigit():
            audio_format.channels = int(channels)
        if asr := fmt.get("asr"):
            audio_format.sample_rate = int(asr)

        return StreamDetails(
            provider=self.instance_id,
            item_id=item_id,
            audio_format=audio_format,
            media_type=MediaType.TRACK,
            stream_type=StreamType.CUSTOM,
            # Seek is approximate (CBR extrapolation from ``abr``); good enough for
            # m4a/aac 140 which is near-CBR. ``get_audio_stream`` honors the seek.
            can_seek=True,
            allow_seek=True,
            expiration=expiration,
            # YouTube paces delivery to real-time; mark the stream so MA doesn't
            # try to read ahead faster than playback.
            is_realtime=True,
            # Hand the already-resolved fmt dict to get_audio_stream so the first
            # chunk fetch doesn't spend another extraction round-trip.
            data={"fmt": fmt, "abr_kbps": float(fmt.get("abr") or 0)},
        )

    async def get_audio_stream(
        self, streamdetails: StreamDetails, seek_position: int = 0
    ) -> AsyncGenerator[bytes]:
        """Yield the audio bytes of a track, with bounded-Range chunking + retry.

        See :func:`.helpers.stream_in_chunks` for the chunking/retry contract.

        :param streamdetails: The stream details returned by :meth:`get_stream_details`;
            must carry ``data["fmt"]`` (the initial yt-dlp format dict) and
            ``data["abr_kbps"]`` (for the CBR seek-position-to-byte translation).
        :param seek_position: Playback start offset in seconds. Translated to a byte
            offset using ``abr_kbps``; exact for CBR (m4a 140 is close to CBR).
        """
        data = streamdetails.data or {}
        fmt = data.get("fmt")
        if not isinstance(fmt, dict):
            # No fmt handed over — fall back to a fresh extraction. Keeps the
            # path working for any callers that build StreamDetails elsewhere.
            fmt = await extract_stream_format(
                streamdetails.item_id,
                quality=self.quality,
                po_token_server_url=self.po_token_server_url or None,
                prefer_client=self._preferred_client,
            )
        start_byte = 0
        if seek_position > 0:
            abr_kbps = float(data.get("abr_kbps") or fmt.get("abr") or 0)
            if abr_kbps > 0:
                # kbps → bytes/second = kbps * 1000 / 8
                start_byte = int(seek_position * abr_kbps * 125)
        async for chunk in stream_in_chunks(
            self.mass.http_session,
            streamdetails.item_id,
            fmt,
            quality=self.quality,
            po_token_server_url=self.po_token_server_url or None,
            start_byte=start_byte,
            prefer_client=self._preferred_client,
            on_client_change=self._promote_preferred_client,
            logger=self.logger,
        ):
            yield chunk

    def _promote_preferred_client(self, client: str) -> None:
        """Pin ``client`` as the preferred player_client for future playbacks.

        Called by :func:`stream_in_chunks` after a mid-track 403 cascade
        succeeds, with the yt-dlp key of the client that recovered the
        stream. Writing it to :attr:`_preferred_client` makes the next
        extraction start from the known-good client instead of re-walking
        the hardcoded cascade and eating the same 403 round-trip.

        No-op when the client is already the preferred one — common when the
        probe set it minutes ago and a transient CDN hiccup triggered the
        in-stream cascade anyway.
        """
        if client == self._preferred_client:
            return
        self.logger.info(
            "promoting player_client %s to preferred (was %s) after in-stream recovery",
            client,
            self._preferred_client or "<none>",
        )
        self._preferred_client = client
