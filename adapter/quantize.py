"""Local on-box quantization wrapper for MiniMax-Music3 (11B BFP8 conversion).

Moatgate never hosts or redistributes MiniMax weights. After the user accepts
the upstream MiniMax-Music3 Community License and downloads MiniMaxAI/MiniMax-Music3
directly from Hugging Face into MOATGATE_RAW_WEIGHTS_DIR, this script converts
the weights locally into BFP8 Blackhole cache under MOATGATE_QUANT_OUT_DIR.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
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


def main() -> int:
    raw_dir = Path(os.environ.get("MOATGATE_RAW_WEIGHTS_DIR", ""))
    out_dir = Path(os.environ.get("MOATGATE_QUANT_OUT_DIR", ""))
    repo = os.environ.get("MOATGATE_MODEL_REPO", "MiniMaxAI/MiniMax-Music3")
    qfmt = os.environ.get("MOATGATE_QUANT_FORMAT", "bfp8")

    if not raw_dir.is_dir():
        sys.stderr.write(f"minimax-music3 quantize: raw HF directory not found: {raw_dir}\n")
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"MOATGATE_QUANT_PROGRESS 0.05 Starting local {qfmt} conversion for {repo}", flush=True)

    custom_cmd = os.environ.get("MOATGATE_MUSIC3_QUANT_CMD", "").strip()
    if custom_cmd:
        cmd = shlex.split(custom_cmd) + ["--raw-dir", str(raw_dir), "--out-dir", str(out_dir), "--format", qfmt]
        rc = subprocess.call(cmd, env=_clean_env())
        if rc == 0:
            print("MOATGATE_QUANT_PROGRESS 1.00 Local quantization complete", flush=True)
        return rc

    plugin_dir = Path(__file__).resolve().parent.parent
    conv_candidates: list[Path] = [
        Path(os.environ.get("MM3_CONVERT_SCRIPT", str(plugin_dir / "engine" / "model" / "mm3_convert.py"))),
    ]
    if os.environ.get("MM3_ROOT"):
        conv_candidates.append(Path(os.environ["MM3_ROOT"]) / "model" / "mm3_convert.py")
        conv_candidates.append(Path(os.environ["MM3_ROOT"]) / "mm3_convert.py")
    conv_candidates.append(plugin_dir / "engine" / "model" / "mm3_convert.py")
    conv = next((p for p in conv_candidates if p.is_file()), None)
    if conv is None:
        sys.stderr.write(
            "minimax-music3 quantize: mm3_convert.py not found "
            "(set MOATGATE_MUSIC3_QUANT_CMD or MM3_CONVERT_SCRIPT)\n"
        )
        return 3

    env = _clean_env()
    env.setdefault("MM3_HF_DIR", str(raw_dir))
    env.setdefault("MM3_CACHE_DIR", str(out_dir))
    print(f"MOATGATE_QUANT_PROGRESS 0.15 Running {conv.name} locally -> {out_dir}", flush=True)
    rc = subprocess.call([sys.executable, "-u", str(conv)], env=env)
    if rc != 0:
        return rc

    (out_dir / ".quantized_ok").write_text(f"repo={repo}\nformat={qfmt}\nsource={raw_dir}\n", encoding="utf-8")
    print("MOATGATE_QUANT_PROGRESS 1.00 Local quantization complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
