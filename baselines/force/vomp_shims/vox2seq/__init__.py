"""Stand-in for VoMP's compiled vox2seq extension (third_party/vomp/extensions/vox2seq): exposes the extension's OWN
pure-PyTorch implementation (its vox2seq/pytorch subpackage) instead of the CUDA module _C, which is not built here.
Only VoMP's serialized attention calls it; the released model uses windowed (swin) attention."""
from pathlib import Path

__path__.append(str(Path(__file__).resolve().parents[4] / "third_party/vomp/extensions/vox2seq/vox2seq"))
from . import pytorch  # noqa: E402  (their pytorch/ subpackage, found through __path__)
from .pytorch import decode, encode  # noqa: E402,F401
