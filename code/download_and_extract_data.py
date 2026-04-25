import os
import subprocess
import tempfile
from pathlib import Path

import py7zr


def download_and_extract_data():
    """
    Clone the public data repository that holds inputs.7z (tracked via Git LFS),
    download the real 7z file using git-lfs, extract it into ./inputs, and
    clean up the temporary clone.

    Requirements:
        - git
        - git-lfs
        - py7zr
    """

    raw_dir = Path("./")
    raw_dir.mkdir(exist_ok=True)

    repo_url = "https://github.com/AnetaGancheva/observer_skill_Yu_Kelling_Trueskill_project.git"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        print(f"Cloning data repo into temporary directory: {tmpdir_path}")

        # 1) Clone repo (shallow clone is fine; we only need current files)
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(tmpdir_path)],
                check=True,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "git is not installed or not on PATH. Please install git first."
            )

        # 2) Ensure LFS is available and pull LFS objects (inputs.7z)
        try:
            subprocess.run(
                ["git", "lfs", "install"],
                cwd=tmpdir_path,
                check=True,
            )
            subprocess.run(
                ["git", "lfs", "pull"],
                cwd=tmpdir_path,
                check=True,
            )
        except FileNotFoundError:
            raise RuntimeError(
                "git-lfs is not installed or not on PATH.\n"
                "Install it (e.g. `sudo apt install git-lfs`, then `git lfs install`) "
                "and rerun this function."
            )

        # 3) Locate inputs.7z inside the cloned repo
        src_7z = tmpdir_path / "inputs.7z"
        if not src_7z.exists():
            raise FileNotFoundError(
                f"inputs.7z not found in the cloned repo at {src_7z}.\n"
                "Check that the file exists in the GitHub repository root."
            )

        print(f"Found archive: {src_7z}")

        # 4) Extract directly from the temp repo into ./inputs
        print(f"Extracting {src_7z} into {raw_dir} ...")
        with py7zr.SevenZipFile(src_7z, mode="r") as archive:
            archive.extractall(path=raw_dir)

    # Temporary directory is automatically removed when exiting the context manager
    print("Data successfully downloaded and extracted into ./inputs.")