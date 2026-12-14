"""Load MIRAGE multi-turn cases (MMMT) into `Case` objects.

Dataset: https://huggingface.co/datasets/Project-AgML/MIRAGE (CC-BY-SA 4.0)
Configs used here: MMMT_Direct (main) and MMMT_Decomp (adds known/missing goal).
Splits: train 3,876 / dev 878 / test 861.

The label is `decision` inside the JSON string `raw_metadata`: "<Clarify>" or "<Respond>".

Images: rows hold only {"bytes": None, "path": <sha256>}. The pictures sit in
<config>/images/image-<config>-000-of-001.zip (about 1.3 GB for MMMT), one
uncompressed JPEG per entry, named by that sha256. `ImageStore` reads them from
a local copy of the zip if you downloaded it (scripts/00_download_images.py),
otherwise straight from Hugging Face, fetching only the bytes of each image.
Each image is saved once to data/images/ so agents read it from disk.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from src.contracts import Case

REPO = "Project-AgML/MIRAGE"
IMAGE_DIR = Path("data/images")
LOCAL_ZIP_DIR = Path("data/mirage_zips")


def zip_name(config: str) -> str:
    return f"{config}/images/image-{config.lower()}-000-of-001.zip"


class ImageStore:
    """Fetches MIRAGE images by sha256 from the config's zip (local if present, else remote)."""

    def __init__(self, config: str):
        local = LOCAL_ZIP_DIR / zip_name(config)
        if local.exists():
            fh = open(local, "rb")
        else:
            from huggingface_hub import HfFileSystem
            fh = HfFileSystem().open(f"datasets/{REPO}/{zip_name(config)}", "rb", block_size=2**20)
        self.zip = zipfile.ZipFile(fh)
        self.names = set(self.zip.namelist())

    def get(self, sha: str) -> bytes | None:
        return self.zip.read(sha) if sha in self.names else None


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    parts = [c.get("text") for c in content or [] if c.get("type") == "text" and c.get("text")]
    return "\n".join(parts)


def _save_image(img, out: Path) -> bool:
    """`img` may be a PIL image, a dict with bytes, or raw bytes. Returns True if saved."""
    from PIL import Image

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        return True
    if hasattr(img, "save"):                      # already a PIL image
        img.convert("RGB").save(out, "JPEG", quality=92)
        return True
    data = img.get("bytes") if isinstance(img, dict) else img
    if isinstance(data, (bytes, bytearray)):
        Image.open(io.BytesIO(data)).convert("RGB").save(out, "JPEG", quality=92)
        return True
    return False


def row_to_case(row: dict, split: str, save_images: bool = True,
                store: ImageStore | None = None) -> Case:
    meta = json.loads(row.get("raw_metadata") or "{}")
    msgs = row.get("messages") or []
    user_msgs = [m for m in msgs if m.get("role") == "user"]
    asst_msgs = [m for m in msgs if m.get("role") == "assistant"]

    decision = (meta.get("decision") or "").strip("<> ").capitalize()
    label = decision if decision in ("Clarify", "Respond") else None

    paths: list[str] = []
    if save_images:
        for i, img in enumerate(row.get("images") or []):
            out = IMAGE_DIR / f"{row['id']}_{i}.jpg"
            try:
                if (isinstance(img, dict) and img.get("bytes") is None and img.get("path")
                        and store is not None and not out.exists()):
                    img = store.get(img["path"]) or img
                if _save_image(img, out):
                    paths.append(str(out))
            except Exception as e:
                print(f"  ! could not save image {i} of {row['id']}: {e}")

    return Case(
        case_id=row["id"],
        split=split,
        dialogue=_text_of(user_msgs[-1]) if user_msgs else "",
        image_paths=paths,
        label=label,
        expert_next=_text_of(asst_msgs[-1]) if asst_msgs else None,
        known_goal=meta.get("known_goal"),
        missing_goal=meta.get("missing_goal"),
    )


def load_cases(config: str = "MMMT_Direct", split: str = "dev", limit: int | None = None,
               save_images: bool = True) -> list[Case]:
    from datasets import load_dataset

    ds = load_dataset(REPO, config, split=split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))
    store = ImageStore(config) if save_images else None
    return [row_to_case(row, split, save_images, store) for row in ds]
