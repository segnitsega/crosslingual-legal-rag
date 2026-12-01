"""Optional Playwright scraper for pages whose content is rendered in the browser.

Use this only when :class:`scraping.html_scraper.HTMLScraper` cannot see the
legal text or PDF links. Ordinary server-rendered pages should stay on HTTP.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from .base_scraper import (
    DEFAULT_USER_AGENT,
    ScraperError,
)
from .html_scraper import HTMLScraper

logger = logging.getLogger(__name__)


class BrowserScraperError(ScraperError):
    """Playwright could not render a page, or the browser could not be started."""


class BrowserScraper:
    """Open a page in Chromium and reuse the HTML parser on the rendered DOM."""

    def __init__(
        self,
        html_scraper: HTMLScraper | None = None,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        navigation_timeout_ms: int = 30_000,
        headless: bool = True,
        wait_until: str = "domcontentloaded",
    ) -> None:
        self.parser = html_scraper or HTMLScraper()
        self.user_agent = user_agent
        self.navigation_timeout_ms = navigation_timeout_ms
        self.headless = headless
        self.wait_until = wait_until

    def scrape(
        self,
        url: str,
        *,
        pdf_selectors: list[str] | None = None,
        pdf_url_pattern: str | None = None,
        wait_for_selector: str | None = None,
        navigation_timeout_ms: int | None = None,
        html_output_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Render ``url`` and return the same structure as the HTML scraper."""

        html, final_url = self.fetch_html(
            url,
            wait_for_selector=wait_for_selector,
            navigation_timeout_ms=navigation_timeout_ms,
        )
        parsed = self.parser.parse(
            html,
            final_url,
            requested_url=url,
            status_code=200,
            pdf_selectors=pdf_selectors,
            pdf_url_pattern=pdf_url_pattern,
        )
        if html_output_dir is not None:
            parsed["html_path"] = str(self.parser.save_html(html_output_dir, final_url, html))
        return parsed

    def fetch_html(
        self,
        url: str,
        *,
        wait_for_selector: str | None = None,
        navigation_timeout_ms: int | None = None,
    ) -> tuple[str, str]:
        """Return rendered HTML and the final page URL.

        The browser, context, and Playwright driver are always closed.
        """

        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserScraperError(
                "Playwright is not installed. Install it and run "
                "'python -m playwright install chromium' before using scraper_type='browser'."
            ) from exc

        timeout_ms = self.navigation_timeout_ms if navigation_timeout_ms is None else navigation_timeout_ms
        playwright = None
        browser = None
        context = None
        try:
            playwright = sync_playwright().start()
            browser = playwright.chromium.launch(headless=self.headless)
            context = browser.new_context(user_agent=self.user_agent, locale="am-ET")
            page = context.new_page()
            page.set_default_timeout(timeout_ms)
            page.goto(url, wait_until=self.wait_until, timeout=timeout_ms)
            if wait_for_selector:
                page.wait_for_selector(wait_for_selector, timeout=timeout_ms)
            else:
                page.wait_for_load_state("load", timeout=timeout_ms)
            return page.content(), page.url
        except BrowserScraperError:
            raise
        except Exception as exc:
            logger.error("Browser scraping failed for %s: %s", url, exc)
            raise BrowserScraperError(f"Browser scraping failed for {url}: {exc}") from exc
        finally:
            self._close_quietly(context, browser, playwright)

    @staticmethod
    def _close_quietly(context: Any, browser: Any, playwright: Any) -> None:
        for label, resource, method_name in (
            ("browser context", context, "close"),
            ("browser", browser, "close"),
            ("playwright", playwright, "stop"),
        ):
            if resource is None:
                continue
            method = getattr(resource, method_name, None)
            if method is None:
                continue
            try:
                method()
            except Exception:
                logger.warning("Failed to close %s", label, exc_info=True)
