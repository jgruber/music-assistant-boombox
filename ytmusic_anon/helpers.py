"""
Async wrappers around ytmusicapi and yt-dlp for the anonymous YouTube Music provider.

ytmusicapi and yt-dlp are both blocking; Music Assistant is fully async. Every call goes
through asyncio.to_thread so the event loop stays free. Nothing here holds a long-lived
YTMusic client: ytmusicapi is cheap to construct (it hits one InnerTube config endpoint
on first use and then caches internally), and keeping it per-call keeps the module free
of shared mutable state.

All functions here are unauthenticated. See the project memory for why ([[project_goal]]).
"""

from __future__ import annotations

import asyncio
import importlib
import logging
from collections.abc import AsyncGenerator, Callable
from typing import Any, Literal

import aiohttp
import ytmusicapi

from .constants import QUALITY_FORMAT_SELECTORS, YT_DOMAIN

YTMSearchFilter = Literal["artists", "albums", "songs", "playlists", "videos"]

_LOGGER = logging.getLogger(__name__)


def _client(language: str) -> ytmusicapi.YTMusic:
    """Return an unauthenticated YTMusic client for the given language code."""
    return ytmusicapi.YTMusic(language=language)


async def ytm_search(
    query: str,
    language: str,
    ytm_filter: YTMSearchFilter | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Search YouTube Music anonymously."""

    def _run() -> list[dict[str, Any]]:
        # ytmusicapi 1.12.3 matches the result shelf title against English literals,
        # so filtered searches return nothing in most non-English locales. We force
        # English here regardless of the display language.
        ytm = ytmusicapi.YTMusic(language="en")
        results = ytm.search(query=query, filter=ytm_filter, limit=limit)
        # Normalize artist/playlist id fields so parsers can look up a single key.
        for r in results:
            rtype = r.get("resultType")
            if rtype == "artist":
                if r.get("artists"):
                    r["id"] = r["artists"][0]["id"]
                    r["name"] = r["artists"][0]["name"]
                elif r.get("browseId"):
                    r["id"] = r["browseId"]
                    r["name"] = r.get("artist", r.get("name", ""))
            elif rtype == "playlist":
                r["id"] = r.get("playlistId") or r.get("browseId")
        return results[:limit]

    return await asyncio.to_thread(_run)


async def ytm_get_artist(prov_artist_id: str, language: str) -> dict[str, Any]:
    """Fetch artist details by channel id."""

    def _run() -> dict[str, Any]:
        ytm = _client(language)
        try:
            artist = ytm.get_artist(channelId=prov_artist_id)
        except KeyError:
            # Non-music channels (uploaders without an "Artist" page) fall back to get_user.
            try:
                user = ytm.get_user(channelId=prov_artist_id)
                artist = {"channelId": prov_artist_id, "name": user["name"]}
            except KeyError:
                artist = {"channelId": prov_artist_id, "name": "Unknown"}
        # get_artist drops the channelId it was called with when the backend returns a
        # redirected one, so pin it back.
        artist["channelId"] = prov_artist_id
        return artist

    return await asyncio.to_thread(_run)


async def ytm_get_artist_albums(
    prov_artist_id: str, language: str, params: str | None = None
) -> list[dict[str, Any]]:
    """Fetch all albums for an artist. Uses the artist page's embedded list by default."""

    def _run() -> list[dict[str, Any]]:
        ytm = _client(language)
        artist = ytm.get_artist(channelId=prov_artist_id)
        albums_section = artist.get("albums") or {}
        if albums_section.get("browseId") and albums_section.get("params"):
            # Full discography endpoint when the artist has more albums than fit on the page.
            return ytm.get_artist_albums(
                channelId=albums_section["browseId"],
                params=albums_section["params"],
            )
        return albums_section.get("results", [])

    return await asyncio.to_thread(_run)


async def ytm_get_album(prov_album_id: str, language: str) -> dict[str, Any]:
    """Fetch album details and tracks by browseId."""

    def _run() -> dict[str, Any]:
        ytm = _client(language)
        return ytm.get_album(browseId=prov_album_id)

    return await asyncio.to_thread(_run)


async def ytm_get_track(prov_track_id: str, language: str) -> dict[str, Any] | None:
    """Fetch song details by videoId. Returns None when the video is gone."""

    def _run() -> dict[str, Any] | None:
        ytm = _client(language)
        song = ytm.get_song(videoId=prov_track_id)
        if "videoDetails" not in song:
            return None
        details = song["videoDetails"]
        track: dict[str, Any] = {
            "videoId": details["videoId"],
            "title": details["title"],
            "duration": details.get("lengthSeconds"),
            "artists": [{"channelId": details["channelId"], "name": details["author"]}],
            "isAvailable": song.get("playabilityStatus", {}).get("status") == "OK",
        }
        thumbs: list[dict[str, Any]] = []
        micro = song.get("microformat", {}).get("microformatDataRenderer", {})
        if micro_thumbs := micro.get("thumbnail", {}).get("thumbnails"):
            thumbs.extend(micro_thumbs)
        if detail_thumbs := details.get("thumbnail", {}).get("thumbnails"):
            thumbs.extend(detail_thumbs)
        if thumbs:
            track["thumbnails"] = thumbs
        return track

    return await asyncio.to_thread(_run)


async def ytm_get_playlist(
    prov_playlist_id: str, language: str, limit: int | None = None
) -> dict[str, Any]:
    """Fetch a playlist and its tracks."""

    def _run() -> dict[str, Any]:
        ytm = _client(language)
        pl = ytm.get_playlist(playlistId=prov_playlist_id, limit=limit)
        # ytmusicapi sometimes omits the id in the response.
        pl.setdefault("id", prov_playlist_id)
        return pl

    return await asyncio.to_thread(_run)


async def ytm_get_watch_playlist(
    prov_video_id: str, language: str, limit: int = 25
) -> dict[str, Any]:
    """Fetch the "radio" watch playlist for a video id — used for similar tracks."""

    def _run() -> dict[str, Any]:
        ytm = _client(language)
        return ytm.get_watch_playlist(
            videoId=prov_video_id,
            playlistId=f"RDAMVM{prov_video_id}",
            limit=limit,
            radio=True,
        )

    return await asyncio.to_thread(_run)


async def ytm_get_home(language: str, limit: int = 3) -> list[dict[str, Any]]:
    """Fetch the YouTube Music home feed (anonymous, country-shaped by the language code)."""

    def _run() -> list[dict[str, Any]]:
        ytm = _client(language)
        return ytm.get_home(limit=limit)

    return await asyncio.to_thread(_run)


async def ytm_get_mood_categories(language: str) -> dict[str, Any]:
    """Fetch the mood & genre categories for browse."""

    def _run() -> dict[str, Any]:
        ytm = _client(language)
        return ytm.get_mood_categories()

    return await asyncio.to_thread(_run)


_YT_DLP_MOD: Any = None


def _get_yt_dlp() -> Any:
    """Import yt_dlp lazily — the module is heavy and only needed at playback time."""
    global _YT_DLP_MOD
    if _YT_DLP_MOD is None:
        _YT_DLP_MOD = importlib.import_module("yt_dlp")
    return _YT_DLP_MOD


def installed_ytdlp_version() -> str:
    """Return the version of the currently-loaded yt-dlp, or ``""`` if not importable."""
    try:
        return str(_get_yt_dlp().version.__version__)
    except Exception:  # noqa: BLE001 — a broken yt-dlp install is the exact case the updater fixes
        return ""


async def pypi_latest_version(
    http_session: aiohttp.ClientSession, project: str
) -> str | None:
    """Return the latest release version of a PyPI project, or ``None`` on error.

    One small GET to the PyPI JSON API. The response is ~50 KiB and PyPI serves
    it with a sensible cache header, so even a daily call is near-free. Called
    only from the yt-dlp updater's idle loop.
    """
    try:
        async with http_session.get(
            f"https://pypi.org/pypi/{project}/json", timeout=aiohttp.ClientTimeout(total=15)
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
        return None
    version = data.get("info", {}).get("version")
    return str(version) if version else None


# Clients whose URLs accept ffmpeg's open-ended ``Range: bytes=0-`` request,
# ordered by preference. yt-dlp merges each listed client's format list and
# then the quality selector picks a format — so when all of them have the
# same m4a 140, the first one here isn't guaranteed to win; m4a/bestaudio
# plus this order is what lands on ios_producer today. On a playback-time
# 403 the stream path re-extracts with later entries in turn, so the order
# here also defines the fallback cascade.
#
# ios_producer (new in yt-dlp 2026.11.23) is the current survivor: as of
# 2026-11-26, googlevideo's CDN started 403-ing naked GETs on tv_simply
# URLs too (the 2026-11-01 fallback), and ios_producer URLs still accept
# the plain open-ended Range ffmpeg sends by default. mweb is a last-ditch
# fallback kept only for the no-PO-token path.
_CLIENT_CASCADE_WITH_PO: tuple[str, ...] = ("ios_producer", "tv_simply")
_CLIENT_CASCADE_NO_PO: tuple[str, ...] = ("ios_producer", "tv_simply", "mweb")


async def extract_stream_format(
    video_id: str,
    quality: str = "best",
    po_token_server_url: str | None = None,
    verbose: bool = False,
    exclude_clients: tuple[str, ...] = (),
    prefer_client: str | None = None,
) -> dict[str, Any]:
    """Resolve the best anonymous audio stream for a videoId.

    Returns the yt-dlp format dict for the chosen stream (keys: url, abr, asr,
    audio_channels, audio_ext, ...). Caller is responsible for extracting the url
    and expiry — we never cache the result here because the signed URL expires.

    Anonymous access notes (YouTube, 2026-ish):
      * Every modern yt-dlp client (web, web_music, tv_simply, mweb) now
        requires a GVS PO Token to get playable audio formats — without one
        YouTube only serves image/thumbnail entries, which the format selector
        then rejects. The baseline anonymous path therefore requires a PO
        token sidecar that signs each request. We integrate with
        `bgutil-ytdlp-pot-provider` (ships in the upstream MA addon repo as
        "YouTube Music PO Token Generator"); if the user hasn't configured
        one we fall back to tv_simply + mweb anyway, which lets `yt-dlp`
        surface the real "PO required" error to them clearly.
      * YouTube signs stream URLs with a JS ``n`` and signature challenge;
        yt-dlp needs a JS runtime (deno) available on PATH to solve them.
        Deno is baked into the add-on image, but the EJS challenge-solver
        feature has to be enabled explicitly in ``ydl_opts``.
    """

    cascade = _CLIENT_CASCADE_WITH_PO if po_token_server_url else _CLIENT_CASCADE_NO_PO
    # When the background probe found a currently-working client, put it at
    # the head so yt-dlp's format merge gives it a shot before the hardcoded
    # cascade — important when the probe discovered a new client (e.g. the
    # next ios_producer-equivalent) that outranks our hardcoded preferences.
    ordered = (prefer_client, *cascade) if prefer_client else cascade
    clients: list[str] = []
    for c in ordered:
        if c and c not in exclude_clients and c not in clients:
            clients.append(c)
    if not clients:
        raise RuntimeError(
            f"No player_client left to try for {video_id} "
            f"(excluded: {', '.join(exclude_clients)})"
        )

    def _run() -> dict[str, Any]:
        yt_dlp = _get_yt_dlp()
        selector_expr = QUALITY_FORMAT_SELECTORS.get(quality, QUALITY_FORMAT_SELECTORS["best"])
        extractor_args: dict[str, Any] = {
            "youtube": {
                "skip": ["translated_subs", "dash"],
                "player_client": list(clients),
            },
        }
        if po_token_server_url:
            # bgutil-ytdlp-pot-provider's extractor-arg key.
            extractor_args["youtubepot-bgutilhttp"] = {"base_url": [po_token_server_url]}

        ydl_opts: dict[str, Any] = {
            "quiet": not verbose,
            "verbose": verbose,
            "extractor_args": extractor_args,
            # Opt-in to yt-dlp's EJS challenge solver. The option is called
            # `remote_components` and takes a set of ``<component>:<source>``
            # strings. "ejs:github" fetches the solver from yt-dlp-ejs on
            # first use (cached under the venv), then runs it under our baked
            # deno for YouTube's n/signature challenges.
            "remote_components": {"ejs:github"},
        }
        url = f"{YT_DOMAIN}/watch?v={video_id}"
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            selector = ydl.build_format_selector(selector_expr)
            fmt = next(selector({"formats": info["formats"]}), None)
            if not fmt:
                raise RuntimeError(f"No playable audio format for {video_id}")
            return fmt

    return await asyncio.to_thread(_run)


def picked_client_of(fmt: dict[str, Any]) -> str:
    """Return the googlevideo URL's ``c=`` tag for a resolved format.

    Googlevideo stream URLs tag which InnerTube client requested them in the
    ``c=`` query parameter (e.g. ``IOS_PRODUCER``, ``TVHTML5_SIMPLY``, ``WEB_REMIX``).
    This is the InnerTube client-name, NOT yt-dlp's player_client key — see
    :func:`ytdlp_client_for_url_tag` for the translation needed before using
    it as an ``exclude_clients`` entry or a ``prefer_client`` value.
    """
    from urllib.parse import parse_qs, urlparse

    return parse_qs(urlparse(fmt.get("url", "")).query).get("c", ["?"])[0]


def ytdlp_client_for_url_tag(url_tag: str) -> str | None:
    """Translate a googlevideo ``c=`` tag to yt-dlp's ``player_client`` key.

    YouTube's InnerTube client-name and yt-dlp's player_client key don't line
    up by casefolding: the URL tag ``TVHTML5_SIMPLY`` is yt-dlp key
    ``tv_simply``, ``WEB_REMIX`` is ``web_music``, etc. We walk
    ``INNERTUBE_CLIENTS`` at runtime so new clients appear automatically as
    yt-dlp adds them — the mapping lives inside each client's
    ``INNERTUBE_CONTEXT.client.clientName``.

    Returns the yt-dlp key, or ``None`` if no match is found (e.g. the yt-dlp
    install has been rearranged, or the URL tag is unknown).
    """
    if not url_tag or url_tag == "?":
        return None
    try:
        innertube_clients = _get_yt_dlp().extractor.youtube._base.INNERTUBE_CLIENTS
    except (AttributeError, ImportError):
        return None
    target = url_tag.upper()
    for key, cfg in innertube_clients.items():
        client_name = (
            ((cfg.get("INNERTUBE_CONTEXT") or {}).get("client") or {}).get("clientName")
        )
        if client_name and str(client_name).upper() == target:
            return str(key)
    return None


# 1 MiB read window: big enough that we don't chat with googlevideo over every
# frame, small enough that a 403 part-way through a long track doesn't lose
# more than ~1 MiB of buffered bytes to the re-extract-and-resume path.
_STREAM_CHUNK_BYTES = 1 << 20


async def stream_in_chunks(
    http_session: aiohttp.ClientSession,
    video_id: str,
    fmt: dict[str, Any],
    *,
    quality: str = "best",
    po_token_server_url: str | None = None,
    start_byte: int = 0,
    prefer_client: str | None = None,
    on_client_change: Callable[[str], None] | None = None,
    logger: logging.Logger | None = None,
) -> AsyncGenerator[bytes]:
    """Yield the audio bytes of ``video_id`` with bounded ``Range`` requests.

    Googlevideo's CDN has been toggling whether open-ended ``Range: bytes=N-``
    gets a 206 or a 403 (see 2026-11-01 and 2026-11-26 incidents in
    :pypattern:`pot_version_drift_symptoms`). Bounded ranges of the form
    ``bytes=START-END`` have kept returning 206 across both breaks, so we do
    the paging ourselves rather than hand the URL to ffmpeg and hope.

    On a 403 (or URL expiry) mid-stream, we re-extract with the next client in
    :data:`_CLIENT_CASCADE_WITH_PO` / :data:`_CLIENT_CASCADE_NO_PO` and resume
    at the same byte offset. The m4a container is byte-addressable at any
    offset within the same codec, so a resume at offset N decodes cleanly.

    :param http_session: MA's shared aiohttp session (``mass.http_session``).
    :param video_id: The YouTube videoId.
    :param fmt: The yt-dlp format dict returned by :func:`extract_stream_format`,
        with ``url`` and the ``c=`` client tag embedded in the URL's query.
    :param quality: Quality selector key, passed through to re-extracts.
    :param po_token_server_url: PO Token sidecar URL, passed through to re-extracts.
    :param start_byte: Byte offset to start the stream at. Callers that have a
        seek-in-seconds translate the time to bytes themselves (CBR assumption).
    :param prefer_client: yt-dlp player_client to try first on any re-extract.
        Usually the provider's probe-cached preferred client.
    :param on_client_change: Optional callback invoked (exactly once per cascade)
        with the yt-dlp player_client key of the client that ended up working,
        after the first successful chunk from it. Lets the provider promote
        that client to its persistent ``_preferred_client`` so the next
        playback starts on a known-good client instead of re-walking the
        cascade. Never called if no cascade was needed (the original client
        worked), and never called with the client that was passed in as the
        initial ``fmt``.
    :param logger: Optional provider logger; a module logger is used otherwise.
    """
    log = logger or _LOGGER
    excluded: set[str] = set()
    current_fmt = fmt
    offset = start_byte
    total: int | None = None
    did_cascade = False
    change_reported = False

    def _exclude(url_tag: str) -> None:
        # excluded must hold yt-dlp keys, since that is what extract_stream_format
        # filters its cascade against. The URL's c= tag is the InnerTube
        # client-name (upper case, different spelling), not the yt-dlp key.
        key = ytdlp_client_for_url_tag(url_tag)
        excluded.add(key or url_tag)

    # First chunk also tells us the total size via Content-Range, which lets
    # us tell EOF from "connection dropped mid-chunk".
    while True:
        url = current_fmt["url"]
        end = offset + _STREAM_CHUNK_BYTES - 1
        headers = {"Range": f"bytes={offset}-{end}"}
        try:
            async with http_session.get(url, headers=headers) as resp:
                if resp.status == 403:
                    # one of the CDN's "URL still signed, but not for you" cases.
                    # Re-extract with the next client and resume from this offset.
                    failing_tag = picked_client_of(current_fmt)
                    _exclude(failing_tag)
                    log.warning(
                        "googlevideo 403 for %s on client %s at byte offset %d; "
                        "retrying with next player_client (excluded: %s)",
                        video_id,
                        failing_tag,
                        offset,
                        ", ".join(sorted(excluded)) or "none",
                    )
                    current_fmt = await extract_stream_format(
                        video_id,
                        quality=quality,
                        po_token_server_url=po_token_server_url,
                        exclude_clients=tuple(excluded),
                        prefer_client=prefer_client,
                    )
                    did_cascade = True
                    continue
                resp.raise_for_status()
                if total is None:
                    # Content-Range: bytes 0-1048575/3105990
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        try:
                            total = int(cr.rsplit("/", 1)[1])
                        except ValueError:
                            total = None
                # Successful response after a cascade: the client we just got
                # bytes from is the one the provider should prefer next time.
                if did_cascade and not change_reported and on_client_change is not None:
                    winner_tag = picked_client_of(current_fmt)
                    winner_key = ytdlp_client_for_url_tag(winner_tag)
                    if winner_key:
                        try:
                            on_client_change(winner_key)
                        except Exception:  # noqa: BLE001 — never kill a stream on a callback bug
                            log.exception(
                                "on_client_change callback raised for %s; continuing stream",
                                winner_key,
                            )
                        change_reported = True
                async for chunk in resp.content.iter_chunked(64 * 1024):
                    yield chunk
                    offset += len(chunk)
        except aiohttp.ClientError as err:
            # Network wobble inside a chunk: re-request the same range with a
            # fresh URL, since the CDN may also have rotated edge servers.
            log.warning(
                "chunk fetch failed for %s at byte offset %d (%s); re-extracting",
                video_id,
                offset,
                err.__class__.__name__,
            )
            _exclude(picked_client_of(current_fmt))
            current_fmt = await extract_stream_format(
                video_id,
                quality=quality,
                po_token_server_url=po_token_server_url,
                exclude_clients=tuple(excluded),
                prefer_client=prefer_client,
            )
            did_cascade = True
            continue
        if total is not None and offset >= total:
            return


# A well-known public video used solely to probe which player_clients still
# yield a playable audio format against googlevideo's current CDN rules.
# Any evergreen, publicly listed music video works; this one is stable across
# regions and has existed for over a decade. The provider only hits it from
# the background probe, never from user-facing playback.
_PROBE_VIDEO_ID = "dQw4w9WgXcQ"


async def discover_working_client(
    po_token_server_url: str | None,
    *,
    quality: str = "best",
    candidates: tuple[str, ...] | None = None,
    logger: logging.Logger | None = None,
) -> str | None:
    """Return the first ``player_client`` whose stream URL plays with plain GET.

    Iterates every anonymous-capable client yt-dlp knows about (keys of
    :data:`yt_dlp.extractor.youtube._base.INNERTUBE_CLIENTS`, filtered to the
    ones that don't need auth), tries an extraction for :data:`_PROBE_VIDEO_ID`
    with each, and asks googlevideo for ``Range: bytes=0-``. Returns the name
    of the first client that gets a 206, or ``None`` if every candidate fails.

    The caller is expected to cache the result (the probe takes several seconds
    per candidate, and with 10+ candidates a cold miss is slow).

    :param po_token_server_url: PO token sidecar URL, forwarded to extraction.
    :param quality: Format selector key, forwarded to extraction.
    :param candidates: Override the candidate list. When ``None``, every
        non-auth client yt-dlp exposes is tried, with the known-good cascade
        (``ios_producer``, ``tv_simply``) first so a healthy system picks a
        winner on the first try.
    :param logger: Optional provider logger; a module logger is used otherwise.
    """
    import urllib.error
    import urllib.request

    log = logger or _LOGGER
    if candidates is None:
        yt_dlp = _get_yt_dlp()
        try:
            all_clients = tuple(
                name
                for name, cfg in yt_dlp.extractor.youtube._base.INNERTUBE_CLIENTS.items()
                if not cfg.get("REQUIRE_AUTH")
            )
        except (AttributeError, ImportError):
            # yt-dlp's internals move; fall back to our hardcoded cascade on break
            all_clients = _CLIENT_CASCADE_NO_PO
        # Put known-good ones first so a healthy system finishes in one probe
        preferred = _CLIENT_CASCADE_WITH_PO if po_token_server_url else _CLIENT_CASCADE_NO_PO
        ordered: list[str] = [c for c in preferred if c in all_clients]
        ordered.extend(c for c in all_clients if c not in ordered)
        candidates = tuple(ordered)

    def _probe_sync(client: str) -> int | str:
        try:
            with yt_dlp.YoutubeDL(
                {
                    "quiet": True,
                    "noprogress": True,
                    "format": QUALITY_FORMAT_SELECTORS.get(quality, "m4a/bestaudio"),
                    "skip_download": True,
                    "extractor_args": {
                        "youtube": {
                            "skip": ["translated_subs", "dash"],
                            "player_client": [client],
                        },
                        **(
                            {"youtubepot-bgutilhttp": {"base_url": [po_token_server_url]}}
                            if po_token_server_url
                            else {}
                        ),
                    },
                    "remote_components": {"ejs:github"},
                }
            ) as ydl:
                info = ydl.extract_info(
                    f"{YT_DOMAIN}/watch?v={_PROBE_VIDEO_ID}", download=False
                )
        except Exception as err:  # noqa: BLE001 — yt-dlp raises many subclasses
            return f"extract: {err.__class__.__name__}"
        url = info.get("url") or ""
        if not url:
            return "extract: no url"
        try:
            req = urllib.request.Request(url, headers={"Range": "bytes=0-"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                return resp.status
        except urllib.error.HTTPError as err:
            return err.code
        except Exception as err:  # noqa: BLE001
            return f"probe: {err.__class__.__name__}"

    yt_dlp = _get_yt_dlp()
    for client in candidates:
        result = await asyncio.to_thread(_probe_sync, client)
        if isinstance(result, int) and 200 <= result < 300:
            log.info("player_client probe: %s works (HTTP %s)", client, result)
            return client
        log.debug("player_client probe: %s -> %s", client, result)
    log.warning(
        "player_client probe: no candidate returned 2xx (tried %s)", ", ".join(candidates)
    )
    return None
