"""Optional: download the image zip once (about 1.3 GB) for fast full runs.

Not needed for the 50-case pilot: without it, images are fetched one by one
from Hugging Face. Do this before running all 878 dev / 861 test cases.

    python scripts/00_download_images.py              # MMMT_Direct
    python scripts/00_download_images.py MMMT_Decomp
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import hf_hub_download  # noqa: E402

from src.data.mirage import LOCAL_ZIP_DIR, REPO, zip_name  # noqa: E402

config = sys.argv[1] if len(sys.argv) > 1 else "MMMT_Direct"
p = hf_hub_download(REPO, zip_name(config), repo_type="dataset", local_dir=str(LOCAL_ZIP_DIR))
print(f"Saved {p}")
