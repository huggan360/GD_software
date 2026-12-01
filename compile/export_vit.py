"""Exportera ViT:n till vit/vit.pth: ger kategoripoäng och bildens embedding (384 tal, längd 1) som minnet använder.

Körs på PC:n med torch 2.6 (samma som Pi:n) efter en ny träning i GD_vision:
    ~/.cache/gd_vit_export/venv/bin/python compile/export_vit.py ~/Projects/GD/GD_vision/models/fridge-categories/last.pth vit/vit.pth
Kopiera sedan filen till GD_software/vit/vit.pth på Pi:n. Rättelserna i memory/memory.json hör till
embeddings från en viss modell, så efter en ny modell bör minnet byggas om.
"""
import json
import sys
from pathlib import Path

import torch
from torch import nn

VISION = Path.home() / "Projects/GD/GD_vision"
sys.path.insert(0, str(VISION))
sys.path.insert(0, str(VISION / "compile"))
from export import CropPreparation  # noqa: E402  Exakt samma bildförberedelse som Pi:ns modell.
from utilities.model import load_classifier  # noqa: E402


class Features(nn.Module):
    """ViT -> (kategoripoäng, embedding med längden 1)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        features = self.model.forward_head(self.model.forward_features(x), pre_logits=True)
        return self.model.get_classifier()(features), nn.functional.normalize(features, dim=1)


class Runtime(nn.Module):
    def __init__(self, traced):
        super().__init__()
        self.prepare = CropPreparation()
        self.network = traced

    def forward(self, rgb: torch.Tensor):
        return self.network(self.prepare(rgb))


def main(checkpoint, output):
    model, classes = load_classifier(checkpoint, torch.device("cpu"))
    traced = torch.jit.trace(Features(model.eval()), torch.zeros(1, 3, 224, 224))
    runtime = torch.jit.script(Runtime(traced).eval())
    torch.jit.save(runtime, str(output), _extra_files={"metadata.json": json.dumps({"classes": classes, "input": "uint8 RGB HWC", "output": "logits, features"})})
    loaded = torch.jit.load(str(output))
    logits, features = loaded(torch.randint(0, 256, (120, 80, 3), dtype=torch.uint8))
    print(output, tuple(logits.shape), tuple(features.shape))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
