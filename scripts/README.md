ipynbs and other scripts to actually execute pruning, training, etc.

## Notebooks
- `hepex_prune.ipynb`: HE-PEx (prune, permute, pack, expand) on VGG16 with `PrunePermutePackPruner`, tiles matched to the im2col packer in `src/HEMatMul`. Prints client input ciphertexts, ct x pt multiplications and result ciphertexts after every step, compares against channel pruning at the same client-ciphertext budget, and optionally evaluates and fine-tunes on ImageNet (`DATA_SOURCE = "imagenet_hf"`). Results go to `runs/vgg16-hepex/`.
