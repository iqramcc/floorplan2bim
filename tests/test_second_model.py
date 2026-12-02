"""Gap G10: model selection keeps HRNet default behaviour and adds a DeepLabV3+ twin."""
import json
import unittest
from pathlib import Path

import torch

from src import config as cfg
from src import model as M

HRNET_PARAMS = 37_871_182   # FloorplanNet(pretrained=False), default config
REF_CKPT = Path(__file__).resolve().parents[1] / 'checkpoints/web3/hrnet_rtx3080_seed8964/best.pt'


def _forward(net, size=64):
    net.eval()
    with torch.no_grad():
        return net(torch.randn(2, 3, size, size, generator=torch.Generator().manual_seed(0)))


class DefaultUnchanged(unittest.TestCase):
    def test_default_arch_is_hrnet(self):
        self.assertEqual(cfg.MODEL_ARCH, 'hrnet')   # FP_MODEL unset in the test environment
        self.assertEqual(M.checkpoint_arch({'settings': {}}), 'hrnet')   # pre-G10 manifests

    def test_default_build_is_floorplannet_bitwise_same(self):
        torch.manual_seed(1)
        a = M.build_model(pretrained=False)
        torch.manual_seed(1)
        b = M.FloorplanNet(pretrained=False)
        self.assertIs(type(a), M.FloorplanNet)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for (_, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
            self.assertTrue(torch.equal(x, y))
        for x, y in zip(_forward(a), _forward(b)):
            self.assertTrue(torch.equal(x, y))
            self.assertEqual(x.shape[-2:], (64, 64))

    def test_param_count_pinned(self):
        n = sum(p.numel() for p in M.FloorplanNet(pretrained=False).parameters())
        self.assertEqual(n, HRNET_PARAMS)

    @unittest.skipUnless(REF_CKPT.is_file(), 'reference checkpoint not present')
    def test_reference_checkpoint_still_loads(self):
        state = torch.load(REF_CKPT, map_location='cpu', weights_only=True)
        net = M.load_checkpoint_model(state)
        self.assertIs(type(net), M.FloorplanNet)


class DeepLab(unittest.TestCase):
    def test_contract_and_backward(self):
        net = M.build_model('deeplabv3plus', pretrained=False)
        net.train()
        bd, room = net(torch.randn(2, 3, 64, 64))
        self.assertEqual(tuple(bd.shape), (2, cfg.NUM_BD_CLASSES, 64, 64))
        self.assertEqual(tuple(room.shape), (2, cfg.NUM_ROOM_CLASSES, 64, 64))
        (bd.mean() + room.mean()).backward()
        self.assertTrue(all(p.grad is not None for p in net.parameters() if p.requires_grad))
        fused = M.fuse_logits(bd, room)
        self.assertEqual(tuple(fused.shape), (2, 64, 64))

    def test_checkpoint_roundtrip_selects_arch_from_manifest(self):
        net = M.build_model('deeplabv3plus', pretrained=False)
        settings = {k: json.loads(json.dumps(getattr(cfg, k))) for k in M.ARCH_KEYS['deeplabv3plus']}
        state = {'model': net.state_dict(), 'manifest': {'settings': {**settings, 'MODEL_ARCH': 'deeplabv3plus'}}}
        loaded = M.load_checkpoint_model(state)
        self.assertIsInstance(loaded, M.DeepLabV3PlusNet)
        for x, y in zip(_forward(net), _forward(loaded)):
            self.assertTrue(torch.equal(x, y))

    def test_arch_mismatch_rejected(self):
        settings = {k: json.loads(json.dumps(getattr(cfg, k))) for k in M.ARCH_KEYS['deeplabv3plus']}
        settings['DLV3_ASPP_DIM'] = 128
        with self.assertRaises(ValueError):
            M.check_arch_settings({'settings': {**settings, 'MODEL_ARCH': 'deeplabv3plus'}})
        with self.assertRaises(ValueError):
            M.check_arch_settings({'settings': {'MODEL_ARCH': 'nope'}})


if __name__ == '__main__':
    unittest.main()
