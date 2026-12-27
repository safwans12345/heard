"""Get the two open speech models once. After that Heard never needs the internet."""
import os

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

BASE = "openai/whisper-large-v3-turbo"
SECOND = "dys-asr/parakeet-rnnt-0.6b-all-syn-chunk-cutout-soup"
REVISIONS = {
    "openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
    SECOND: "1825bdcce7bccd0db87412c8cf12b8240826ffc1",
    "extraordinarylab/parakeet-unified-en-0.6b": "e3bdf45cee1bb97798e2833f4465fd728044952c",  # SECOND before its impaired-speech training, for comparison
    "openai/whisper-small.en": "e8727524f962ee844a7319d92be39ac1bd25655a",
}


def fetch(base=BASE, downloading=lambda: None):
    """Folder holding the model. Goes online only if it isn't on this computer yet."""
    want = dict(revision=REVISIONS[base], allow_patterns=["*.json", "*.txt", "model.safetensors"])
    try:
        return snapshot_download(base, local_files_only=True, **want)
    except LocalEntryNotFoundError:
        downloading()
        return snapshot_download(base, **want)
