Validation testing

Run `python -m pytest` from the repository root (`pytest.ini` puts the root on the import path).

- `test_model.py`: VGG16 architecture and conv shapes; checks the pretrained weights load (skipped when they cannot be downloaded).
- `test_im2col.py`: im2col against `F.unfold`, a hand-worked example, single convs with assorted kernel/stride/padding/dilation, every VGG16 conv layer, and the full VGG16 with all convs swapped for im2col (float32 and float64).
