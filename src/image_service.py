"""Representative car images from the Wikimedia Commons API.

Only images whose file title matches the predicted brand AND model are returned.
If nothing reliable is found, the caller gets ``None`` and shows a placeholder.
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import quote_plus

import requests

API_URL = "https://commons.wikimedia.org/w/api.php"
# Wikimedia asks API clients to identify themselves. Add your own contact/repo URL here.
HEADERS = {"User-Agent": "AutoMatchAI/1.0 (educational ML portfolio project)"}
TIMEOUT = 8
ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
# Titles containing these words are usually not a picture of the whole car.
EXCLUDED_WORDS = {
    "interior", "engine", "dashboard", "logo", "emblem", "badge", "wheel", "steering",
    "seat", "seats", "cockpit", "console", "diagram", "drawing", "schematic", "map",
    "crash", "accident", "wreck", "headlight", "taillight", "gearbox", "trunk", "cargo",
}


@dataclass(frozen=True)
class CarImage:
    url: str
    title: str
    author: str
    license_name: str
    license_url: str
    source_url: str
    same_generation: bool  # False when only the model family (not every token) matched


@dataclass(frozen=True)
class ImageResult:
    image: CarImage | None
    network_error: bool = False


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _strip_html(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", value or ""))).strip()


def search_links(brand: str, model: str) -> dict[str, str]:
    """Manual search links shown when no image is available."""
    query = quote_plus(f"{brand} {model}")
    return {
        "Wikimedia Commons": f"https://commons.wikimedia.org/w/index.php?search={query}&ns6=1",
        "Web image search": f"https://www.google.com/search?tbm=isch&q={query}+car",
    }


def _search_commons(query: str) -> list[dict]:
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrnamespace": 6, "gsrsearch": query, "gsrlimit": 12,
        "prop": "imageinfo", "iiprop": "url|mime|extmetadata",
        "iiurlwidth": 1000, "origin": "*",
    }
    response = requests.get(API_URL, params=params, headers=HEADERS, timeout=TIMEOUT)
    response.raise_for_status()
    pages = response.json().get("query", {}).get("pages", {})
    return sorted(pages.values(), key=lambda p: p.get("index", 0))


def _to_image(page: dict, same_generation: bool) -> CarImage:
    info = page["imageinfo"][0]
    meta = info.get("extmetadata", {})

    def field(name: str) -> str:
        return _strip_html(meta.get(name, {}).get("value", ""))

    return CarImage(
        url=info.get("thumburl") or info["url"],
        title=page.get("title", "").removeprefix("File:"),
        author=field("Artist") or "Unknown author",
        license_name=field("LicenseShortName") or "See source page",
        license_url=field("LicenseUrl"),
        source_url=info.get("descriptionurl", ""),
        same_generation=same_generation,
    )


@lru_cache(maxsize=256)
def _lookup(brand: str, model: str) -> CarImage | None:
    """Cached lookup. Network exceptions propagate so failures are never cached."""
    brand_tokens = _tokens(brand)
    model_tokens = [t for t in _tokens(model) if t not in brand_tokens] or _tokens(model)
    # The longest alphabetic token is treated as the model-family name (e.g. "elantra").
    family = max((t for t in model_tokens if t.isalpha()), key=len, default=model_tokens[0])

    fallback: CarImage | None = None
    for query in (f"{brand} {model}", f"{model} {brand} car"):
        for page in _search_commons(query):
            info = (page.get("imageinfo") or [{}])[0]
            if info.get("mime") not in ALLOWED_MIME:
                continue
            title_tokens = set(_tokens(page.get("title", "").removeprefix("File:")))
            if title_tokens & EXCLUDED_WORDS or not set(brand_tokens) <= title_tokens:
                continue
            if set(model_tokens) <= title_tokens:
                return _to_image(page, same_generation=True)
            if fallback is None and family in title_tokens:
                fallback = _to_image(page, same_generation=False)
    return fallback


def get_car_image(brand: str, model: str) -> ImageResult:
    """Public entry point. Never raises; reports network problems in the result."""
    try:
        return ImageResult(image=_lookup(brand.strip(), model.strip()))
    except (requests.RequestException, ValueError, KeyError):
        return ImageResult(image=None, network_error=True)
