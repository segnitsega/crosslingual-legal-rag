
"""Collect Ethiopian legal documents from public web pages and PDF files."""

from .base_scraper import (
    BaseScraper,
    FetchError,
    RobotsDisallowedError,
    ScraperError,
    normalize_text,
)
from .browser_scraper import (
    BrowserScraper,
    BrowserScraperError,
)
from .html_scraper import HTMLScraper
from .source_manager import SourceManager

__all__ = [
    "BaseScraper",
    "BrowserScraper",
    "BrowserScraperError",
    "FetchError",
    "HTMLScraper",
    "RobotsDisallowedError",
    "ScraperError",
    "SourceManager",
    "normalize_text",
]
