"""Fake runner for MOATGATE_FAKE=1: serves POST /v1/audio/music for MiniMax-Music3 without cards."""

import os

from moatgate_runner import Runner
from moatgate_runner.fakes import build_music, fake_load


def main() -> None:
    r = Runner("minimax-music3", close_marker="minimax-music3: device closed (fake)")
    build_music(r)
    topo = os.environ.get("MOATGATE_TOPOLOGY", "1card")
    r.on_close(lambda: r.log(f"closing minimax-music3 ({topo})"))
    r.run(lambda rr: fake_load(rr, open_s=0.6, load_s=1.8, warm_s=1.0, cache_s=2.5))


if __name__ == "__main__":
    main()
