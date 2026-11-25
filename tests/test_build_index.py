import json
import subprocess
import sys
from pathlib import Path

import build_index

ROOT = Path(__file__).resolve().parent.parent


def run(*args, cwd=ROOT):
    return subprocess.run([sys.executable, "build_index.py", "--embedding", "hashing", *args], cwd=cwd, capture_output=True, text=True, timeout=300)


def test_build_skip_refuse_and_backup(tmp_path):
    store = tmp_path / "vs"
    first = run("--output", str(store))
    assert first.returncode == 0 and "completed successfully" in first.stdout
    manifest = json.loads((store / "manifest.json").read_text())
    assert manifest["chunk_count"] > 900 and manifest["embedding_model"] == "offline/hashing-bow" and manifest["data_sha256"]
    stamp = (store / "manifest.json").stat().st_mtime_ns

    again = run("--output", str(store))  # identical configuration: nothing happens
    assert again.returncode == 0 and "already up to date" in again.stdout
    assert (store / "manifest.json").stat().st_mtime_ns == stamp

    other = run("--output", str(store), "--chunking", "fixed", "--no-header")  # different config, no --rebuild
    assert other.returncode == 2 and "NOT touched" in other.stdout
    assert json.loads((store / "manifest.json").read_text())["chunk_method"] == "recursive"

    rebuilt = run("--output", str(store), "--chunking", "fixed", "--no-header", "--rebuild")
    assert rebuilt.returncode == 0 and "backed up" in rebuilt.stdout
    assert json.loads((store / "manifest.json").read_text())["chunk_method"] == "fixed"
    backups = list((ROOT / "vector_store_backups").glob(f"{store.name}_*"))
    assert backups and json.loads((backups[0] / "manifest.json").read_text())["chunk_method"] == "recursive"
    for b in backups:  # tidy the project folder after the test
        import shutil

        shutil.rmtree(b)
    if not any((ROOT / "vector_store_backups").iterdir()):
        (ROOT / "vector_store_backups").rmdir()


def test_the_website_modules_never_import_the_indexer():
    """Indexing must be a separate step: no app file may call build_index."""
    for name in ("app.py", "atlas_ui.py", "chatbot.py", *[p.name for p in (ROOT / "app_pages").glob("*.py")]):
        path = ROOT / name if (ROOT / name).exists() else ROOT / "app_pages" / name
        assert "build_index" not in path.read_text(encoding="utf-8").replace("python build_index.py", "").replace("`python build_index.py`", ""), name


def test_refusal_calibration_is_reused_only_for_the_same_data(tmp_path, monkeypatch):
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"minilm|recursive-150-30-hdr": {
        "threshold": 0.54, "data_sha256": "dataset-a",
    }}), encoding="utf-8")
    monkeypatch.setattr(build_index, "CALIBRATION_PATH", path)
    assert build_index.calibrated_threshold("minilm", "recursive-150-30-hdr", "dataset-a") == 0.54
    assert build_index.calibrated_threshold("minilm", "recursive-150-30-hdr", "dataset-b") is None


def test_index_is_rebuilt_when_refusal_threshold_changes():
    config = build_index.ChunkConfig("recursive", 150, 30, True)
    manifest = {
        "embedding_model": "model", "chunk_method": "recursive", "chunk_size": 150,
        "chunk_overlap": 30, "chunk_header": True, "data_sha256": "data",
        "similarity_threshold": 0.25, "threshold_calibrated": False,
    }
    assert build_index.index_is_current(manifest, config, "model", "data", 0.25, False)
    assert not build_index.index_is_current(manifest, config, "model", "data", 0.54, True)
