"""Runtime retrieval policy. Index settings also identify the physical collections."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json


@dataclass(frozen=True)
class IndexSettings:
    parent_target: int = 256
    parent_max: int = 512
    parent_overlap: int = 0
    child_max: int = 128
    child_overlap: int = 50
    dense_model: str = "sentence-transformers/all-mpnet-base-v2"
    sparse_model: str = "Qdrant/bm25"
    metadata_chars: int = 240
    schema_version: int = 1

    @property
    def suffix(self):
        digest = sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()
        return "_token_" + digest[:12]


INDEX = IndexSettings()
MODE = "hybrid"
TOP_K = 25
SCORE_THRESHOLD = None
