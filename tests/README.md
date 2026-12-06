Validation testing

Run `python -m pytest` from the repository root (`pytest.ini` puts the root on the import path).

- `test_model.py`: VGG16 architecture and conv shapes; checks the pretrained weights load (skipped when they cannot be downloaded).
- `test_im2col.py`: im2col against `F.unfold`, a hand-worked example, single convs with assorted kernel/stride/padding/dilation, every VGG16 conv layer, and the full VGG16 with all convs swapped for im2col (float32 and float64).
- `test_pruners.py`: `ChanStructPruner` ratio validation, zero ratios leave outputs unchanged, the compact pruned model matches a masked dense reference (VGG16 and VGG11-BN, including a pruned last conv), channel counts and conv/BN/Linear wiring, L1 channel selection, and a smoke run of `finetune`/`evaluate`.
- `test_he_packing.py`: the Python reader for HE packages (round trip, layout offsets and tiles, bad files, the reference kernel). With `HE_PACKAGE_DIR` set to the folder written by the C++ `test_he_packer`, it also checks that real OpenFHE packages multiply to the C++ result. The C++ tests themselves are described in `src/HEMatMul/packing/README.md`.
