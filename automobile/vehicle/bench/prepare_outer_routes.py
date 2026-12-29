"""Run once per Pi release: .venv/bin/python -m bench.prepare_outer_routes"""
import sys

from .controllers import VENDOR_V4


def main():
    sys.path.insert(0, str(VENDOR_V4))
    from drive_v3.map_model import TrackMap
    from drive_v3.outer_cache import CACHE, prepare
    from drive_v4.core import MAP_PATH
    prepare(TrackMap(MAP_PATH))
    print(CACHE)


if __name__ == "__main__":
    main()
