"""Bundle project code and the existing split manifest for the Colab notebook."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from mri_seg.split import DEFAULT_MANIFEST


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/stage4/colab_project.zip"))
    args = parser.parse_args()
    files = sorted(Path("mri_seg").glob("*.py"))
    files += [Path("requirements-stage1.txt"), Path("requirements-stage2.txt"), DEFAULT_MANIFEST]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        parser.error(f"Run from the project root with the saved manifest. Missing: {', '.join(missing)}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, arcname=path.as_posix())
    print(f"Packed code and manifest in {args.output}")


if __name__ == "__main__":
    main()
