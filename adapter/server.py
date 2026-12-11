"""Real runner: persistent service around MiniMax-Music3 (mm3_arx + mm3_ditx + mm3_dav) behind Moatgate.

TODO(phase 1a/2, needs cards):
- Support 1card, 2card-pipe (AR -> DiT/DAV handover), 3card-tp2 (AR TP=2 + AC), and 4card-tp3 (AR TP=3 + AC);
- Expose POST /v1/audio/music returning 32 kHz stereo WAV;
- Close mesh cleanly on SIGTERM and print the close marker.
"""

import sys


def main() -> None:
    sys.stderr.write("minimax-music3: real card adapter is not implemented yet. "
                     "Run Moatgate with MOATGATE_FAKE=1 to use the fake runner.\n")
    sys.exit(2)


if __name__ == "__main__":
    main()
