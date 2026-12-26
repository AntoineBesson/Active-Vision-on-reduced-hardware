"""The mmcv/mmengine/mmseg stand-ins (models.mmseg_compat) on a synthetic mmseg-style source tree."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from models.mmseg_compat import (  # noqa: E402
    ConvModule,
    MMSegBackbone,
    load_checkpoint_restricted,
    parse_config_text,
    spec_from_checkpoint,
    switch_to_deploy,
)

BACKBONE = '''
import torch.nn as nn
from mmcv.cnn import ConvModule, build_norm_layer, build_activation_layer
from mmengine.model import BaseModule
from mmseg.models.utils import TinyBlock, resize
from mmseg.registry import MODELS
from mmseg.utils import OptConfigType


@MODELS.register_module()
class TinyNet(BaseModule):
    def __init__(self, in_channels=3, channels=8, norm_cfg=dict(type='BN', requires_grad=True),
                 act_cfg=dict(type='ReLU', inplace=True), init_cfg=None, deploy=False):
        super().__init__(init_cfg)
        self.stem = ConvModule(in_channels, channels, 3, stride=8, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg)
        self.block = TinyBlock(channels, norm_cfg=norm_cfg, deploy=deploy)
        self.relu = build_activation_layer(act_cfg)

    def forward(self, x):
        return self.relu(self.block(self.stem(x)))
'''

UTILS = '''
import torch
import torch.nn as nn
from mmcv.cnn import ConvModule, build_norm_layer
from mmengine.model import BaseModule


class TinyBlock(BaseModule):
    """Two parallel conv-BN paths that fold into one conv (the GCNet / RDRNet pattern)."""
    def __init__(self, channels, norm_cfg=dict(type='BN'), deploy=False):
        super().__init__()
        self.deploy = deploy
        if deploy:
            self.reparam = nn.Conv2d(channels, channels, 3, padding=1, bias=True)
        else:
            self.a = ConvModule(channels, channels, 3, padding=1, norm_cfg=norm_cfg, act_cfg=None)
            self.b = ConvModule(channels, channels, 3, padding=1, norm_cfg=norm_cfg, act_cfg=None)

    def forward(self, x):
        return self.reparam(x) if self.deploy else self.a(x) + self.b(x)

    @staticmethod
    def _fold(cm):
        bn = cm.bn
        std = (bn.running_var + bn.eps).sqrt()
        return cm.conv.weight * (bn.weight / std).view(-1, 1, 1, 1), bn.bias - bn.running_mean * bn.weight / std

    def switch_to_deploy(self):
        if self.deploy:
            return
        (wa, ba), (wb, bb) = self._fold(self.a), self._fold(self.b)
        self.reparam = nn.Conv2d(wa.shape[1], wa.shape[0], 3, padding=1, bias=True)
        self.reparam.weight.data, self.reparam.bias.data = (wa + wb).detach(), (ba + bb).detach()
        del self.a, self.b
        self.deploy = True
'''

HEAD = '''
import torch.nn as nn
from mmcv.cnn import ConvModule, build_activation_layer, build_norm_layer
from mmseg.models.decode_heads.decode_head import BaseDecodeHead
from mmseg.models.losses import accuracy
from mmseg.models.utils import resize
from mmseg.registry import MODELS
from mmseg.utils import OptConfigType, SampleList


@MODELS.register_module()
class TinyHead(BaseDecodeHead):
    def __init__(self, in_channels, channels, num_classes, norm_cfg=dict(type='BN'),
                 act_cfg=dict(type='ReLU', inplace=True), **kwargs):
        super().__init__(in_channels, channels, num_classes=num_classes, norm_cfg=norm_cfg, act_cfg=act_cfg,
                         **kwargs)
        self.head = nn.Sequential(
            ConvModule(in_channels, channels, 3, padding=1, norm_cfg=norm_cfg, act_cfg=act_cfg,
                       order=('norm', 'act', 'conv')),
            build_norm_layer(norm_cfg, channels)[1], build_activation_layer(act_cfg))
        self.aux_cls_seg = nn.Conv2d(channels, self.out_channels, 1)

    def forward(self, inputs):
        if self.training:
            return self.cls_seg(self.head(inputs)), self.aux_cls_seg(self.head(inputs))
        return self.cls_seg(self.head(inputs))
'''

CONFIG = '''
norm_cfg = dict(type='BN', requires_grad=True)
crop_size = (64, 64)
data_preprocessor = dict(type='SegDataPreProcessor', size=crop_size, mean=[123.675, 116.28, 103.53],
                         std=[58.395, 57.12, 57.375], bgr_to_rgb=True, pad_val=0, seg_pad_val=255)
model = dict(
    type='EncoderDecoder',
    data_preprocessor=data_preprocessor,
    backbone=dict(type='TinyNet', in_channels=3, channels=8, norm_cfg=norm_cfg, deploy=False),
    decode_head=dict(type='TinyHead', in_channels=8, channels=4 * 2, dropout_ratio=0., num_classes=19,
                     align_corners=False, norm_cfg=norm_cfg,
                     loss_decode=[dict(type='OhemCrossEntropy', thres=0.9, min_kept=131072, loss_weight=1.0)]),
    train_cfg=dict(), test_cfg=dict(mode='whole'))
train_dataloader = dict(dataset=dict(data_prefix=dict(img_path='leftImg8bit/train')))
evil = __import__('os').system('echo should-not-run')
'''


@pytest.fixture()
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "mmseg"
    for sub in ("backbones", "decode_heads", "utils"):
        (root / "models" / sub).mkdir(parents=True)
    (root / "models" / "backbones" / "tiny.py").write_text(BACKBONE)
    (root / "models" / "decode_heads" / "tiny_head.py").write_text(HEAD)
    (root / "models" / "utils" / "basic_block.py").write_text(UTILS)
    return root


def _randomise_bn(model):
    g = torch.Generator().manual_seed(1)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.copy_(torch.rand(m.num_features, generator=g) * 0.2 - 0.1)
            m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.bias.data.copy_(torch.rand(m.num_features, generator=g) * 0.2 - 0.1)


def test_parse_config_text_is_literal_only():
    cfg = parse_config_text(CONFIG)
    model = cfg["model"]
    assert model["backbone"]["type"] == "TinyNet" and model["decode_head"]["channels"] == 8
    assert model["data_preprocessor"]["bgr_to_rgb"] is True
    assert cfg["train_dataloader"]["dataset"]["data_prefix"]["img_path"] == "leftImg8bit/train"
    assert "evil" not in cfg  # calls are skipped, never executed


def test_convmodule_names_match_mmcv():
    m = ConvModule(3, 4, 3, padding=1, norm_cfg=dict(type="BN"), act_cfg=dict(type="ReLU"))
    assert set(m.state_dict()) == {"conv.weight", "bn.weight", "bn.bias", "bn.running_mean", "bn.running_var",
                                   "bn.num_batches_tracked"}
    pre = ConvModule(3, 4, 3, norm_cfg=dict(type="BN"), order=("norm", "act", "conv"))
    assert pre.bn.num_features == 3  # norm before conv normalises the input channels
    assert ConvModule(3, 4, 1, norm_cfg=None).conv.bias is not None  # bias='auto'


def test_build_load_and_deploy(tree: Path, tmp_path: Path):
    spec = parse_config_text(CONFIG)["model"]
    torch.manual_seed(0)
    src = MMSegBackbone.from_spec(tree, spec)
    _randomise_bn(src)
    ckpt = {"meta": {"cfg": CONFIG},
            "state_dict": {**{k: v for k, v in src.state_dict().items()},
                           "auxiliary_head.conv.weight": torch.zeros(1)}}
    path = tmp_path / "tiny.pth"
    torch.save(ckpt, path)

    m = MMSegBackbone.from_checkpoint(tree, path)  # spec read from meta['cfg']
    assert m.weights_info["load"]["dropped"] == ["auxiliary_head.conv.weight"]
    assert "decode_head.aux_cls_seg.weight" in m.state_dict()  # head's own training branch exists
    x = torch.rand(2, 3, 60, 100)  # not a multiple of 32: padded
    with torch.no_grad():
        y = m(x)
        y_src = src.eval()(x)
    assert y.shape == (2, 19, 8, 16)  # covers the input padded to 64 x 128
    assert torch.allclose(y, y_src)
    assert switch_to_deploy(m) == 1
    with torch.no_grad():
        assert torch.allclose(m(x), y, atol=1e-5)
    assert spec_from_checkpoint(ckpt)["decode_head"]["type"] == "TinyHead"


def test_strict_load_rejects_wrong_keys(tree: Path):
    m = MMSegBackbone.from_spec(tree, parse_config_text(CONFIG)["model"])
    state = dict(m.state_dict())
    state["backbone.extra.weight"] = torch.zeros(1)
    with pytest.raises(RuntimeError, match="does not fit"):
        m.load_state(state)


def test_restricted_loader_stubs_foreign_classes(tmp_path: Path):
    import collections
    import pickle

    class Foreign:  # stands for mmengine's HistoryBuffer: not importable at load time
        def __init__(self):
            self.x = 1

    Foreign.__module__ = "fake_history_buffer"
    Foreign.__qualname__ = "HistoryBuffer"
    sys.modules["fake_history_buffer"] = type(sys)("fake_history_buffer")
    sys.modules["fake_history_buffer"].HistoryBuffer = Foreign
    obj = {"state_dict": collections.OrderedDict(w=torch.ones(2)), "message_hub": {"buf": Foreign()}}
    path = tmp_path / "ck.pth"
    torch.save(obj, path, pickle_protocol=pickle.HIGHEST_PROTOCOL)
    del sys.modules["fake_history_buffer"]
    out = load_checkpoint_restricted(path)
    assert torch.equal(out["state_dict"]["w"], torch.ones(2))
    assert type(out["message_hub"]["buf"]).__name__ == "_Stub"


def test_baseline_val_curves_cli(tree: Path, tmp_path: Path):
    import json

    import numpy as np
    from PIL import Image

    from scripts import baseline_val_curves as bvc

    rng = np.random.default_rng(0)
    for i in range(2):
        d_img, d_lab = tmp_path / "cs/leftImg8bit/val/lindau", tmp_path / "cs/gtFine/val/lindau"
        d_img.mkdir(parents=True, exist_ok=True)
        d_lab.mkdir(parents=True, exist_ok=True)
        Image.fromarray((rng.random((64, 128, 3)) * 255).astype(np.uint8)).save(
            d_img / f"lindau_000000_{i:06d}_leftImg8bit.png")
        Image.fromarray(rng.choice(np.array([7, 8, 26, 0], dtype=np.uint8), (64, 128))).save(
            d_lab / f"lindau_000000_{i:06d}_gtFine_labelIds.png")
    m = MMSegBackbone.from_spec(tree, parse_config_text(CONFIG)["model"])
    torch.save({"meta": {"cfg": CONFIG}, "state_dict": m.state_dict()}, tmp_path / "tiny.pth")
    (tmp_path / "models.json").write_text(json.dumps({"models": [
        {"name": "tiny", "kind": "mmseg", "root": str(tree), "checkpoint": str(tmp_path / "tiny.pth")}]}))
    bvc.main(["run", "--models", str(tmp_path / "models.json"), "--cityscapes", str(tmp_path / "cs"),
              "--out", str(tmp_path / "out"), "--scales", "0.5,1", "--limit", "2", "--device", "cpu"])
    summary = json.loads((tmp_path / "out/baselines_cityscapes_val.json").read_text())
    s = summary["models"]["tiny"]["scales"]
    assert set(s) == {"0.5", "1"} and all(0.0 <= v["miou"] <= 100.0 for v in s.values())
    z = np.load(tmp_path / "out/tiny_confusions.npz")
    assert z["s1_per_image"].shape == (2, 19, 19)
    assert z["s1_per_image"].sum() == z["s1_total"].sum() > 0


def test_logits_picked_by_channel_count():
    """SCTNet's head returns (features, logits): the 19-channel map must be used, not the first."""
    from models.mmseg_compat import MMSegBackbone

    class Head(torch.nn.Module):
        out_channels = 19

        def forward(self, x):
            return torch.zeros(1, 128, 4, 8), torch.ones(1, 19, 4, 8)

    m = MMSegBackbone(torch.nn.Identity(), Head(), [0, 0, 0], [1, 1, 1])
    out = m(torch.rand(1, 3, 32, 64))
    assert out.shape == (1, 19, 4, 8) and float(out.min()) == 1


def test_eomt_class_order():
    from scripts.baseline_val_curves import CITYSCAPES_RAW_IDS, CITYSCAPES_TRAIN_NAMES, eomt_class_order

    names = dict(zip(CITYSCAPES_RAW_IDS, CITYSCAPES_TRAIN_NAMES))
    assert eomt_class_order(list(CITYSCAPES_RAW_IDS), names) == list(range(19))
    assert eomt_class_order(list(CITYSCAPES_RAW_IDS)[::-1], names) == list(range(19))[::-1]
    assert eomt_class_order(list(range(19)), {}) == list(range(19))
    with pytest.raises(ValueError):
        eomt_class_order(list(CITYSCAPES_RAW_IDS), {**names, 7: "sidewalk", 8: "road"})
