"""Download and extract the four original Figshare v8 image archives."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
from zlib import crc32


@dataclass(frozen=True)
class Archive:
    first: int
    last: int
    file_id: int
    md5: str

    @property
    def name(self) -> str:
        return f"brainTumorDataPublic_{self.first}-{self.last}.zip"


# File IDs and checksums from the version 8 Figshare API record.
ARCHIVES = (
    Archive(1, 766, 3381290, "74b949ad33f042e6e103523091cd1428"),
    Archive(767, 1532, 3381296, "7e8a875500d2c8a346f270538e29890e"),
    Archive(1533, 2298, 3381293, "8227bf6080cb71f15a88be8d25c79ae7"),
    Archive(2299, 3064, 3381302, "b378a80d6174e5317d59eb28430c6652"),
)


def archive_md5(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "md5").hexdigest()


def download(archive: Archive, destination: Path) -> None:
    url = f"https://ndownloader.figshare.com/files/{archive.file_id}"
    print(f"Downloading {archive.name}", flush=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as target:
        temporary = Path(target.name)
    try:
        with urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            copyfileobj(source, target, length=1024 * 1024)
        if archive_md5(temporary) != archive.md5:
            raise ValueError(f"Downloaded archive failed the publisher checksum: {archive.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def extract(archive: Archive, source: Path, raw_dir: Path) -> None:
    expected = {f"{index}.mat" for index in range(archive.first, archive.last + 1)}
    with ZipFile(source) as zipped:
        records = [
            (PurePosixPath(member.filename).name, member)
            for member in zipped.infolist()
            if not member.is_dir() and member.filename.endswith(".mat")
        ]
        if len(records) != len(expected) or {name for name, _ in records} != expected:
            raise ValueError(f"{source} does not contain the expected numbered MATLAB records")
        written = 0
        for name, member in records:
            destination = raw_dir / name
            if destination.is_file() and destination.stat().st_size == member.file_size:
                if crc32(destination.read_bytes()) == member.CRC:
                    continue
            # Write only the expected basename and publish it after the ZIP CRC is checked.
            with zipped.open(member) as stream:
                contents = stream.read()
            with NamedTemporaryFile(dir=raw_dir, delete=False) as target:
                temporary = Path(target.name)
            try:
                temporary.write_bytes(contents)
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            written += 1
        print(f"{archive.name}: {written} extracted, {len(records) - written} reused", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    archives = parser.add_mutually_exclusive_group()
    archives.add_argument("--archive-dir", type=Path, help="Directory containing the official ZIPs. Uses local files only.")
    archives.add_argument("--archive-cache", type=Path, help="Directory where verified ZIPs are downloaded and reused.")
    args = parser.parse_args()
    archive_dir = args.archive_dir or args.archive_cache or args.data_dir / "archives"
    raw_dir = args.data_dir / "raw"
    try:
        for archive in ARCHIVES:
            source = archive_dir / archive.name
            if source.exists():
                if archive_md5(source) != archive.md5:
                    raise ValueError(f"Publisher checksum mismatch. Replace the file and retry: {source}")
            elif args.archive_dir is not None:
                raise FileNotFoundError(f"Missing local archive: {source}")
            else:
                archive_dir.mkdir(parents=True, exist_ok=True)
                download(archive, source)
            raw_dir.mkdir(parents=True, exist_ok=True)
            extract(archive, source, raw_dir)
    except (OSError, ValueError, BadZipFile) as exc:
        parser.exit(1, f"Dataset setup failed: {exc}\n")


if __name__ == "__main__":
    main()
