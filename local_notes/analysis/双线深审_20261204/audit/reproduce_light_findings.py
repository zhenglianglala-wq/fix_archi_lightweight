"""Independent CPU audit; synthetic counterexamples, not accuracy results."""
import json
import sys
import argparse
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[4]
parser = argparse.ArgumentParser()
parser.add_argument('--code-root', default=str(ROOT / '纠错/代码'))
parser.add_argument('--output', default='light_reproduction_results.json')
args = parser.parse_args()
sys.path.insert(0, args.code_root)
from light_correction.model import GLLightMambaCorrector
from light_correction.lite_vmamba import LiteVMambaTEncoder, load_official_vmamba_into_lite

torch.set_num_threads(2)
torch.manual_seed(20261204)
results = {}

# Actual production step, controlled heads. Positive inner probability but a
# conservative outer gate leaves the deployed candidate below the threshold.
model = GLLightMambaCorrector(backbone_mode='lite')
model.eval()
with torch.no_grad():
    for p in model.proposal_head.parameters():
        p.zero_()
    model.proposal_head[-1].bias.copy_(torch.tensor([10., -.02]))
    current = torch.zeros(1, 1, 64, 64)
    out = model(torch.rand(1, 3, 64, 64), current)
    inner = out['candidate_logit'].sigmoid().mean().item()
    actual = out['candidate'].mean().item()
    assert inner > .5 and actual < .5
    results['probability_contract'] = {
        'sigmoid_candidate_logit': inner,
        'candidate': actual,
        'hard_decisions_disagree': True,
        'max_abs_error': (out['candidate_logit'].sigmoid() - out['candidate']).abs().max().item(),
    }

# freeze_for_accept_stage changes requires_grad, but training calls train()
# recursively, retaining stochastic frozen backbone/prototype behavior.
model = GLLightMambaCorrector(backbone_mode='lite', use_o1_birth=True, use_o3_prototype=True)
model.freeze_for_accept_stage()
model.train()
rgb = torch.rand(1, 3, 64, 64)
with torch.no_grad():
    rgb1 = model.encode_rgb(rgb)['rgb_roof_logits']
    rgb2 = model.encode_rgb(rgb)['rgb_roof_logits']
    difference = (rgb1-rgb2).abs().max().item()
    assert difference > 0
    assert not any(p.requires_grad for p in model.rgb_encoder.parameters())
    results['frozen_stage_train_mode'] = {
        'rgb_encoder_training': model.rgb_encoder.training,
        'prototype_training': model.o3_matcher.training,
        'frozen_rgb_max_abs_repeated_output_difference': difference,
    }

# Invalid/missing checkpoint structure silently produces zero inherited tensors.
scratch = Path(__file__).resolve().parent / 'empty_vmamba_checkpoint.pt'
torch.save({'model': {}}, scratch)
try:
    report = load_official_vmamba_into_lite(LiteVMambaTEncoder(), str(scratch))
    assert report['loaded_tensors'] == 0
    results['empty_pretrained_accepted'] = report
finally:
    scratch.unlink()

outpath = Path(__file__).resolve().parent / args.output
outpath.write_text(json.dumps(results, indent=2), encoding='utf-8')
print(json.dumps(results, indent=2))
