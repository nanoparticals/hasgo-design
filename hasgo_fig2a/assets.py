"""Resolve external research inputs; never store them in the source tree."""
from hashlib import file_digest
from pathlib import Path
from urllib.request import urlretrieve

HASGO = "5ba3522dd0f90725a2b005188e21721b6360f0e4"
RAW = f"https://raw.githubusercontent.com/Fil-end/HASGO/{HASGO}/"
OMAT = ("https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/"
        "mace-omat-0-medium.model")

def sha(path: Path) -> str:
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()

def resolve_input(path, cache, name, url, expected_sha=None):
    target = Path(path) if path else Path(cache) / name
    if path is None and not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".part")
        try:
            print(f"Downloading {url}", flush=True)
            urlretrieve(url, tmp)
            if expected_sha and sha(tmp) != expected_sha:
                raise ValueError(f"Checksum mismatch: {url}")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    if not target.is_file():
        raise FileNotFoundError(target)
    if expected_sha and sha(target) != expected_sha:
        raise ValueError(f"Checksum mismatch: {target}")
    return target
