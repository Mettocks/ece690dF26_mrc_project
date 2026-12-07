"""VGG16 with torchvision's default (ImageNet) pretrained weights.

This is the plaintext reference model. Later stages (im2col packing, HE
matrix multiplication, pruning) take their layer parameters from here.

Run ``python -m src.model.model`` from the repo root to print the network and
the shape of every convolution layer. Pass ``--image path.jpg`` to classify an
image, or ``--no-weights`` to skip the weight download (random init).
"""

import argparse

import torch
from torch import nn
from torchvision.models import VGG16_Weights, vgg16

# Default input to VGG16: one RGB 224x224 ImageNet image.
INPUT_SHAPE = (1, 3, 224, 224)
DEFAULT_WEIGHTS = VGG16_Weights.DEFAULT


def load_vgg16(pretrained=True, device="cpu"):
    """Return VGG16 in eval mode.

    pretrained=True loads torchvision's default ImageNet weights
    (VGG16_Weights.DEFAULT, 71.6% top-1); they are downloaded once and cached
    under ~/.cache/torch. pretrained=False gives a randomly initialized model
    with the same architecture, which is enough for shape and im2col checks.
    """
    model = vgg16(weights=DEFAULT_WEIGHTS if pretrained else None)
    return model.to(device).eval()


def preprocess():
    """The resize / crop / normalize transform the default weights expect."""
    return DEFAULT_WEIGHTS.transforms()


def class_names():
    return DEFAULT_WEIGHTS.meta["categories"]


@torch.no_grad()
def classify(model, images, top_k=5):
    """Return (probabilities, class indices) of the top_k classes per image."""
    device = next(model.parameters()).device
    probabilities = model(images.to(device)).softmax(dim=1)
    return probabilities.topk(top_k, dim=1)


def conv_layers(model, input_shape=INPUT_SHAPE):
    """List every Conv2d in the model with the input shape it receives.

    Returns a list of (name, conv, input_shape, output_shape), in forward
    order. Shapes come from a real forward pass of a zero tensor, so they stay
    correct if the architecture is changed (for example by pruning).
    """
    records, hooks = [], []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            def hook(module, inputs, output, name=name):
                records.append((name, module, tuple(inputs[0].shape), tuple(output.shape)))
            hooks.append(module.register_forward_hook(hook))
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            model(torch.zeros(input_shape, device=device))
    finally:
        for handle in hooks:
            handle.remove()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", help="Classify this image file")
    parser.add_argument("--no-weights", action="store_true",
                        help="Use random weights instead of downloading the pretrained ones")
    args = parser.parse_args()

    model = load_vgg16(pretrained=not args.no_weights)
    print(model)
    from src.model.im2col import matrix_shape

    print(f"\nConvolution layers for input {INPUT_SHAPE} (im2col: X'[M,K] @ W'[K,C]):")
    for name, conv, in_shape, out_shape in conv_layers(model):
        m, k, c = matrix_shape(conv, in_shape)
        print(f"  {name:12s} {str(in_shape):20s} -> {str(out_shape):20s} "
              f"M={m:<6d} K={k:<5d} C={c}")

    if args.image:
        from PIL import Image
        image = preprocess()(Image.open(args.image).convert("RGB")).unsqueeze(0)
        probabilities, indices = classify(model, image)
        names = class_names()
        print(f"\nTop-5 for {args.image}:")
        for p, i in zip(probabilities[0].tolist(), indices[0].tolist()):
            print(f"  {p:6.2%}  {names[i]}")


if __name__ == "__main__":
    main()
