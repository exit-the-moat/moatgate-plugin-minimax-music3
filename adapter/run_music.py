"""Container-aware CLI music generation bridge for MiniMax-Music3."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


_SECRET_SUBSTRINGS = (
    "PASSWORD", "PASSWD", "SECRET", "TOKEN", "API_KEY", "APIKEY",
    "PRIVATE_KEY", "ACCESS_KEY", "CREDENTIAL", "AUTH", "COOKIE",
    "OIDC", "JWT", "SIGNING_KEY",
)
_SAFE_ENV_EXACT = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "LANG", "TERM", "TZ", "SHELL",
    "TMPDIR", "TEMP", "TMP", "PYTHONPATH", "PYTHONUNBUFFERED",
    "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE", "VIRTUAL_ENV",
    "LD_LIBRARY_PATH", "ARCH_NAME",
    "OMP_NUM_THREADS", "OMP_WAIT_POLICY", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
    "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
    "SYSTEMROOT", "COMSPEC", "WINDIR",
})
_SAFE_ENV_PREFIXES = ("LC_", "XDG_", "TT_", "TTNN_", "MOATGATE_", "MM3_")


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env: dict[str, str] = {}
    for k, v in os.environ.items():
        ku = k.upper()
        if any(s in ku for s in _SECRET_SUBSTRINGS):
            continue
        if k in _SAFE_ENV_EXACT or ku.startswith(_SAFE_ENV_PREFIXES):
            env[k] = v
    if extra:
        env.update(extra)
    return env


def _resolve_model_dir() -> Path | None:
    for p in os.environ.get("MOATGATE_MODEL_PATHS", "").split(os.pathsep):
        if p and Path(p).is_dir():
            return Path(p)
    cands = [
        Path(os.environ.get("MOATGATE_MODELS_DIR", "/data/models/hf")) / "MiniMaxAI/MiniMax-Music3@main",
    ]
    for env_key in ("MOATGATE_WEIGHTS_DIR", "MM3_WEIGHTS_DIR"):
        val = os.environ.get(env_key, "").strip()
        if val:
            cands.append(Path(val))
    for cand in cands:
        if cand.is_dir():
            return cand
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--request", default=os.environ.get("MOATGATE_REQUEST_JSON", ""))
    ap.add_argument("--output", default=os.environ.get("MOATGATE_OUTPUT_PATH", ""))
    args = ap.parse_args()
    if not args.request or not args.output:
        sys.stderr.write("Usage: run_music.py --request <req.json> --output <out.wav>\n")
        return 2

    req = json.loads(Path(args.request).read_text(encoding="utf-8"))
    caption = str(req.get("caption") or req.get("prompt") or "Upbeat electronic synth track")
    lyrics = str(req.get("lyrics") or "")
    duration_s = float(req.get("duration_s") or 30.0)
    seed = int(req.get("seed") if req.get("seed") is not None else 0)
    cards = os.environ.get("MOATGATE_CARDS") or os.environ.get("TT_VISIBLE_DEVICES") or "0"
    in_container = Path("/run/.containerenv").exists() or Path("/.dockerenv").exists()

    print("MOATGATE_PROGRESS 1/4 Preparing MiniMax-Music3 prompt & weights", flush=True)
    model_dir = _resolve_model_dir()
    if model_dir is None:
        sys.stderr.write("MiniMax-Music3 weights not found in MOATGATE_MODEL_PATHS; download & quantize first\n")
        return 3

    plugin_dir = Path(__file__).resolve().parent.parent
    mm3_root = Path(os.environ.get("MM3_ROOT", str(plugin_dir / "engine")))
    if not mm3_root.is_dir():
        sys.stderr.write(f"MiniMax-Music3 harness not found at {mm3_root}\n")
        return 3

    with tempfile.TemporaryDirectory(prefix="mg_mm3_") as td:
        td_p = Path(td)
        job_json = td_p / "song.json"
        job_json.write_text(json.dumps({
            "caption": caption, "lyrics": lyrics, "duration_s": duration_s, "seed": seed, "output": args.output,
        }), encoding="utf-8")

        py_parts = [str(mm3_root / "model"), str(mm3_root / "ref"), str(mm3_root)]
        if os.environ.get("PYTHONPATH"):
            py_parts.append(os.environ["PYTHONPATH"])
        env = _clean_env({
            "TT_VISIBLE_DEVICES": cards,
            "MM3_WEIGHTS_DIR": str(model_dir),
            "MM3_CACHE_DIR": os.environ.get("MOATGATE_CACHE_DIR", str(mm3_root / "ttjit")),
            "PYTHONPATH": os.pathsep.join(py_parts),
        })

        print(f"MOATGATE_PROGRESS 2/4 Generating MiniMax-Music3 audio on cards {cards}", flush=True)
        if in_container:
            gen_py = mm3_root / "model" / "gen_song.py"
            if not gen_py.is_file():
                sys.stderr.write(f"MiniMax-Music3 generator script missing at {gen_py}\n")
                return 3
            rc = subprocess.call([sys.executable, "-u", str(gen_py), "--job", str(job_json), "--out", args.output],
                                 cwd=str(mm3_root), env=env)
        else:
            runner = mm3_root / ("run4.sh" if len(cards.split(",")) >= 4 else "run.sh")
            if not runner.is_file():
                sys.stderr.write(f"MiniMax-Music3 host runner missing at {runner}\n")
                return 3
            rc = subprocess.call(["bash", str(runner), str(job_json), args.output], cwd=str(mm3_root), env=env)
        if rc != 0:
            return rc

    if not Path(args.output).is_file():
        sys.stderr.write(f"MiniMax-Music3 did not write output WAV to {args.output}\n")
        return 4
    Path(f"{args.output}.meta.json").write_text(json.dumps({
        "duration_s": duration_s, "seed": seed, "sample_rate": 32000, "task": "music",
    }), encoding="utf-8")
    print("MOATGATE_PROGRESS 4/4 MiniMax-Music3 track ready", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
