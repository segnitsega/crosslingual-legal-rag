"""Reusable HTTP session, retries, and robots.txt checks for legal scrapers."""

from __future__ import annotations

import logging
import time
import urllib.robotparser
from typing import Mapping
from urllib.parse import urljoin, urlsplit, urlunsplit

import requests

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "EthiopianLegalAI-ResearchBot/1.0 "
    "(educational legal-research crawler; respects robots.txt)"
)

REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
RETRYABLE_EXCEPTIONS = (
    requests.Timeout,
    requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)


class ScraperError(Exception):
    """Base error for scraping failures that callers can handle."""


class FetchError(ScraperError):
    """A webpage or file could not be fetched after the allowed attempts."""

    def __init__(self, url: str, message: str, status_code: int | None = None) -> None:
        self.url = url
        self.status_code = status_code
        super().__init__(f"{message} ({url})")


class RobotsDisallowedError(ScraperError):
    """robots.txt disallows fetching this URL for the configured user agent."""

    def __init__(self, url: str) -> None:
        self.url = url
        super().__init__(f"robots.txt disallows fetching {url}")


def normalize_text(value: str | None) -> str:
    """Return Unicode NFC text without changing letters or punctuation.

    Amharic, Afaan Oromoo, and English characters are left intact.
    """

    import unicodedata

    if not value:
        return ""
    return unicodedata.normalize("NFC", value)


class BaseScraper:
    """HTTP helper shared by the HTML scraper and the PDF downloader.

    The scraper identifies itself, waits between requests to the same host,
    retries temporary failures, and honors robots.txt. It does not bypass
    authentication, paywalls, or access controls.
    """

    def __init__(
        self,
        *,
        session: requests.Session | None = None,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = 30.0,
        max_attempts: int = 3,
        backoff_factor: float = 0.5,
        max_backoff: float = 20.0,
        min_interval: float = 1.0,
        max_redirects: int = 5,
        respect_robots: bool = True,
        max_crawl_delay: float = 120.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if min_interval < 0:
            raise ValueError("min_interval cannot be negative")

        self.session = session or requests.Session()
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.backoff_factor = backoff_factor
        self.max_backoff = max_backoff
        self.min_interval = min_interval
        self.max_redirects = max_redirects
        self.respect_robots = respect_robots
        self.max_crawl_delay = max_crawl_delay
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/pdf;q=0.9,*/*;q=0.8",
                "Accept-Language": "am,om,en;q=0.8",
            }
        )
        self._last_request_at: dict[str, float] = {}
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._crawl_delay: dict[str, float] = {}

    def close(self) -> None:
        """Close the underlying HTTP session."""

        self.session.close()

    def get(
        self,
        url: str,
        *,
        stream: bool = False,
        timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> requests.Response:
        """Fetch ``url`` and return the successful response.

        Redirects are followed manually so each hop can be checked against
        robots.txt. The caller must close the response.
        """

        self._validate_http_url(url)
        current = url
        request_timeout = self.timeout if timeout is None else timeout

        for hop in range(self.max_redirects + 1):
            if self.respect_robots and not self._robots_allowed(current):
                raise RobotsDisallowedError(current)

            response = self._send_with_retries(
                current,
                stream=stream,
                timeout=request_timeout,
                extra_headers=extra_headers,
            )
            if response.status_code not in REDIRECT_STATUS_CODES:
                return response

            location = response.headers.get("Location")
            response.close()
            if not location or hop == self.max_redirects:
                raise FetchError(current, "Too many redirects or a redirect without a location")
            current = urljoin(current, location)
            self._validate_http_url(current)

        raise FetchError(url, "Too many redirects")

    def _send_with_retries(
        self,
        url: str,
        *,
        stream: bool,
        timeout: float,
        extra_headers: Mapping[str, str] | None,
    ) -> requests.Response:
        headers = dict(extra_headers) if extra_headers else None
        last_error: Exception | None = None

        for attempt in range(1, self.max_attempts + 1):
            self._wait_turn(url)
            try:
                response = self.session.get(
                    url,
                    timeout=timeout,
                    stream=stream,
                    allow_redirects=False,
                    headers=headers,
                )
            except RETRYABLE_EXCEPTIONS as exc:
                last_error = exc
                if attempt >= self.max_attempts:
                    break
                logger.warning(
                    "Temporary failure fetching %s (attempt %s/%s): %s",
                    url,
                    attempt,
                    self.max_attempts,
                    exc,
                )
                self._sleep_backoff(attempt)
                continue

            status = response.status_code
            if status in REDIRECT_STATUS_CODES or status < 400:
                return response

            if status in RETRYABLE_STATUS_CODES and attempt < self.max_attempts:
                logger.warning(
                    "HTTP %s from %s (attempt %s/%s); retrying",
                    status,
                    url,
                    attempt,
                    self.max_attempts,
                )
                retry_after = response.headers.get("Retry-After")
                response.close()
                self._sleep_backoff(attempt, retry_after=retry_after)
                continue

            response.close()
            raise FetchError(url, f"HTTP {status}", status_code=status)

        raise FetchError(url, f"Request failed after {self.max_attempts} attempts: {last_error}")

    def _validate_http_url(self, url: str) -> None:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise FetchError(url, "Only absolute http and https URLs are supported")

    def _robots_allowed(self, url: str) -> bool:
        parsed = urlsplit(url)
        if parsed.path == "/robots.txt":
            return True

        parser = self._robots_parser(parsed.scheme, parsed.netloc)
        if parser is None:
            return True
        allowed = parser.can_fetch(self.user_agent, url)
        if not allowed:
            logger.info("Skipping %s because robots.txt disallows it", url)
        return allowed

    def _robots_parser(
        self, scheme: str, netloc: str
    ) -> urllib.robotparser.RobotFileParser | None:
        key = netloc.lower()
        if key in self._robots:
            return self._robots[key]

        robots_url = urlunsplit((scheme, netloc, "/robots.txt", "", ""))
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(robots_url)
        try:
            self._wait_turn(robots_url)
            response = self.session.get(
                robots_url,
                timeout=self.timeout,
                allow_redirects=True,
            )
        except requests.RequestException as exc:
            logger.warning("Could not read %s (%s). Continuing without it.", robots_url, exc)
            self._robots[key] = None
            return None

        try:
            if response.status_code >= 400:
                logger.info(
                    "No usable robots.txt at %s (HTTP %s). Continuing.",
                    robots_url,
                    response.status_code,
                )
                self._robots[key] = None
                return None
            parser.parse(response.text.splitlines())
        finally:
            response.close()

        delay = parser.crawl_delay(self.user_agent)
        if delay:
            applied = min(float(delay), self.max_crawl_delay)
            self._crawl_delay[key] = applied
            if applied != float(delay):
                logger.warning(
                    "Crawl-delay for %s is %s seconds; capping waits at %s seconds",
                    netloc,
                    delay,
                    applied,
                )
            else:
                logger.info("Honoring crawl-delay of %s seconds for %s", applied, netloc)

        self._robots[key] = parser
        return parser

    def _wait_turn(self, url: str) -> None:
        host = urlsplit(url).netloc.lower()
        interval = max(self.min_interval, self._crawl_delay.get(host, 0.0))
        if interval <= 0:
            self._last_request_at[host] = time.monotonic()
            return

        elapsed = time.monotonic() - self._last_request_at.get(host, 0.0)
        remaining = interval - elapsed
        if remaining > 0:
            logger.debug("Waiting %.2f seconds before requesting %s", remaining, host)
            time.sleep(remaining)
        self._last_request_at[host] = time.monotonic()

    def _sleep_backoff(self, attempt: int, retry_after: str | None = None) -> None:
        delay = self.backoff_factor * (2 ** (attempt - 1))
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        delay = min(delay, self.max_backoff)
        if delay > 0:
            time.sleep(delay)
