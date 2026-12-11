"""Real card runner: bridges Moatgate music generation route to MiniMax-Music3 harness."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    if os.environ.get("MOATGATE_FAKE", "").lower() in ("1", "true", "yes"):
        from adapter import fake_runner

        fake_runner.main()
        return

    from fastapi import Request
    from fastapi.responses import JSONResponse
    from moatgate_runner import Runner
    from moatgate_runner.bridge import CliJobAdapter

    r = Runner("minimax-music3", close_marker=os.environ.get("MOATGATE_CLOSE_MARKER_TEXT", "MOATGATE_CLOSED"))
    bridge = CliJobAdapter(
        r,
        modality="music",
        cmd_env_var="MOATGATE_MUSIC3_CMD",
        script_candidates=[
            PLUGIN_DIR / "harness" / "gen_music.py",
            PLUGIN_DIR / "adapter" / "run_music.py",
            Path("/opt/minimax-music3/gen_music.py"),
        ],
        default_out_ext="wav",
        default_mime="audio/wav",
    )

    @r.app.post("/v1/audio/music")
    async def music(request: Request):
        if not r.ready.is_set():
            return JSONResponse({"error": {"message": "not ready", "type": "server_error"}}, status_code=503)
        body = await request.json()
        job_id = str(body.get("_job_id") or request.headers.get("x-moatgate-job-id") or "")
        try:
            return await bridge.execute_job(body, job_id=job_id or None)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse({"error": {"message": str(exc), "type": "server_error"}}, status_code=500)

    try:
        r.run(bridge.load)
    except Exception as exc:  # noqa: BLE001
        sys.stderr.write(f"minimax-music3 bridge error: {exc}\n")
        sys.exit(2)


if __name__ == "__main__":
    main()
