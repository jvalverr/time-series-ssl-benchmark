"""Obtain the official UCI HAR archive; no raw data are tracked in Git."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlretrieve
import zipfile

SOURCE = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download UCI HAR for research use")
    parser.add_argument("--destination", default="data/raw")
    args = parser.parse_args()
    dest = Path(args.destination)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "uci_har_source.zip"
    if not path.exists():
        print(f"Downloading official archive: {SOURCE}")
        urlretrieve(SOURCE, path)
    print("Archive SHA256:", hashlib.sha256(path.read_bytes()).hexdigest())
    with zipfile.ZipFile(path) as outer:
        entries = [n for n in outer.namelist() if n.endswith("UCI HAR Dataset.zip")]
        if entries:
            # Current UCI wrapper contains the original zip as a nested archive.
            import io
            nested = zipfile.ZipFile(io.BytesIO(outer.read(entries[0])))
            archive = nested
        else:
            archive = outer
        for member in archive.infolist():
            target = (dest / member.filename).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise ValueError(f"Unsafe archive path: {member.filename}")
        archive.extractall(dest)
    root = dest / "UCI HAR Dataset"
    if not (root / "train" / "Inertial Signals").is_dir():
        raise RuntimeError(f"Unexpected archive structure. Inspect {dest} manually.")
    print(f"Original time-series files available under {root}")


if __name__ == "__main__":
    main()
