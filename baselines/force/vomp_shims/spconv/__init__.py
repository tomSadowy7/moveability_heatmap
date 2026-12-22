"""Stand-in for spconv's SparseConvTensor *container* only. VoMP's inference model (geometry transformer: linear
layers + attention) never runs a sparse convolution; it only stores features + integer coordinates in this object
(vomp/modules/sparse/basic.py). No spconv wheel exists for this PyTorch/CUDA, so this pure-PyTorch class holds the same
fields. Any attempt to use spconv's convolution ops fails with ImportError (nothing else is provided)."""
