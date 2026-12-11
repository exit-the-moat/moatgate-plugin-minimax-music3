# moatgate-plugin-minimax-music3

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **MiniMax-Music3** (full song + singing synthesis, 32 kHz stereo) on 1, 2, 3 or 4 Tenstorrent p150a cards.

| Topology | Cards | 3-min song time |
|---|---|---|
| `1card` | 1 | 232.6 s (4x1 prod: 62.1 songs/h) |
| `2card-pipe` | 2 (unlinked OK) | 165.8 s (RTF 0.92) |
| `3card-tp2` | 3 linked | 105.6 s (RTF 0.59) |
| `4card-tp3` | 4 linked | 94.0 s (RTF 0.52) |

Test in fake mode: `pytest -q tests/fake`.
