import httpx


def test_manifest_valid():
    from pathlib import Path
    from moatgate.plugins.manifest import load_manifest
    m = load_manifest(Path(__file__).resolve().parents[2] / "moatgate.yaml")
    assert m.id == "minimax-music3" and m.modality == "music"
    assert m.licence.attribution == "MiniMax-Music3" and m.licence.osi is False


def test_music_gen(runner):
    base, _ = runner
    r = httpx.post(base + "/v1/audio/music", json={"model": "minimax-music3", "caption": "rock", "lyrics": "[Verse]\nHi", "duration_s": 2}, timeout=15)
    assert r.status_code == 200
    d = r.json()
    assert d["b64_data"] and d["ext"] == "wav" and d["ai_generated"] is True
