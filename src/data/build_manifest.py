import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
MANIFEST_PATH = Path("manifests/dataset-manifest.json")


def compute_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def build_manifest(raw_dir: Path = RAW_DIR, output_path: Path = MANIFEST_PATH) -> dict:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Директория не найдена: {raw_dir}")

    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"В {raw_dir} и подпапках не найдено ни одного CSV-файла.")

    files_info = []
    for path in csv_files:
        df = pd.read_csv(path)
        min_ts = int(df["timestamp"].min())
        max_ts = int(df["timestamp"].max())

        symbol_col = "instrument" if "instrument" in df.columns else "symbol"
        instruments = sorted(df[symbol_col].astype(str).unique().tolist())

        files_info.append(
            {
                "filename": path.name,
                "relative_path": path.as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": compute_sha256(path),
                "row_count": int(len(df)),
                "columns": df.columns.tolist(),
                "instruments": instruments,
                "period": {
                    "start_timestamp_ms": min_ts,
                    "end_timestamp_ms": max_ts,
                    "start_utc": datetime.fromtimestamp(min_ts / 1000, tz=timezone.utc).isoformat(),
                    "end_utc": datetime.fromtimestamp(max_ts / 1000, tz=timezone.utc).isoformat(),
                },
            }
        )

    manifest = {
        "manifest_version": "1.0.0",
        "dataset_id": "marketscreener-2026-10-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": len(files_info),
        "files": files_info,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    result = build_manifest()
    print(f"Успешно учтено файлов: {result['total_files']}")
    print(f"Манифест сохранён в: {MANIFEST_PATH}")
