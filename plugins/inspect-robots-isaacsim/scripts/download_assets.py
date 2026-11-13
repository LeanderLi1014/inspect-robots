"""Download the Franka stack task USD assets into a local directory.

Run on the host with Isaac Lab available:

    /media/li/1/isaac6_env/bin/python scripts/download_assets.py

The five assets (Franka robot, three cubes, and the table) are downloaded under
``~/isaac_assets/``, mirroring the remote Nucleus tree so the local ``usd_path``
can point at them.
"""

from __future__ import annotations

import os

from isaaclab.app import AppLauncher

_ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"
_DOWNLOAD_DIR = os.path.expanduser("~/isaac_assets")

_ASSETS = (
    f"{_ASSET_ROOT}/Isaac/IsaacLab/Robots/FrankaEmika/Legacy/panda_instanceable.usd",
    f"{_ASSET_ROOT}/Isaac/Props/Blocks/blue_block.usd",
    f"{_ASSET_ROOT}/Isaac/Props/Blocks/red_block.usd",
    f"{_ASSET_ROOT}/Isaac/Props/Blocks/green_block.usd",
    f"{_ASSET_ROOT}/Isaac/Props/Mounts/SeattleLabTable/table_instanceable.usd",
)


def main() -> None:
    """Download each asset into ~/isaac_assets, mirroring the remote tree."""
    app = AppLauncher(headless=True).app
    from isaaclab.utils.assets import retrieve_file_path

    for url in _ASSETS:
        local = retrieve_file_path(url, download_dir=_DOWNLOAD_DIR)
        print("DOWNLOADED", url, "->", local)
    app.close()


if __name__ == "__main__":
    main()
