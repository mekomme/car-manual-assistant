"""Sample owner's manuals (manuals.json): official manufacturer PDFs, downloaded once into manuals_cache/ (git-ignored)."""
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
CATALOG = HERE / "manuals.json"
CACHE_DIR = HERE / "manuals_cache"
MAX_BYTES = 30 * 1024 * 1024


def catalog() -> list[dict]:
    return json.loads(CATALOG.read_text(encoding="utf-8"))


def fetch(entry: dict, cache_dir: Path = CACHE_DIR) -> bytes:
    """The manual's PDF bytes: from the cache, or downloaded once from the manufacturer's URL and cached."""
    path = cache_dir / f"{entry['id']}.pdf"
    if path.exists():
        return path.read_bytes()
    if not entry["url"].startswith("https://"):
        raise ValueError("only https manual URLs are allowed")
    request = urllib.request.Request(entry["url"], headers={"User-Agent": "Mozilla/5.0 (car-manual-assistant)"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("the manual is larger than 30MB")
    if not data.startswith(b"%PDF"):
        raise ValueError("the URL did not return a PDF")
    cache_dir.mkdir(exist_ok=True)
    partial = path.with_suffix(".part")  # write then rename: an interrupted download never looks cached
    partial.write_bytes(data)
    partial.replace(path)
    return data
