"""First calibration tile, true V3 checkpoint, native CPU FP32. No fitting."""
import hashlib
import io
import json
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion
import torch
from replay_inputs import HERE, LINES, PROJECT, SOURCES, load_generator, read, read_cache

sys.path.insert(0, str(LINES['light'] / 'code'))
from light_correction.model import GLLightMambaCorrector, run_lite_episode

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def iou(pred, ref, valid):
    return np.count_nonzero(pred & ref & valid) / np.count_nonzero((pred | ref) & valid)

def outline(rgb, mask, valid):
    result = rgb.copy()
    edge = mask ^ binary_erosion(mask, iterations=2)
    result[edge & valid] = (255, 225, 30)
    return Image.fromarray(result).resize((416, 416), Image.Resampling.LANCZOS)

torch.set_num_threads(3)
manifest, files = read_cache()
mod = load_generator('light')
config = read(SOURCES / 'v3_config.json')
partition = read(LINES['light'] / 'runs/v2_lite_vmamba/partition.json')
groups = set(partition['calibration_groups']) - set(config['excluded_groups'])
i, record = next((i,r) for i,r in enumerate(manifest['splits']['validation']) if r['group'] in groups and r['roofs'] > 0)
raw = files[record['cache_file']]
assert hashlib.sha256(raw).hexdigest() == record['cache_sha256']
with np.load(io.BytesIO(raw)) as data:
    ids, valid = data['instances'], data['valid'].astype(bool)
ref = ids > 0
rgb_path = PROJECT / 'datasets/BONAI' / record['image']
assert sha(rgb_path) == record['image_sha256']
rgb = np.array(Image.open(rgb_path).convert('RGB'))
rgb_t = torch.from_numpy(rgb).permute(2,0,1).unsqueeze(0).float() / 255.0
weight_path = SOURCES / 'v3_best.pt'
assert sha(weight_path) == 'd5d3df77dd79a2499bf1858a368e2873b57c6e8c7f08483805cee0af4fbb9177'
model = GLLightMambaCorrector(**config['model']).eval()
model.load_state_dict(torch.load(weight_path, map_location='cpu', weights_only=True)['model'], strict=True)
rule = read(SOURCES / 'v3_dual_shift.json')['selected_rule']
font = ImageFont.truetype('/System/Library/Fonts/STHeiti Medium.ttc', 22)
note = ImageFont.truetype('/System/Library/Fonts/STHeiti Light.ttc', 18)
canvas = Image.new('RGB', (3*416, 2*456+74), 'white')
draw = ImageDraw.Draw(canvas)
result = {'image':record['image'], 'group':record['group'], 'image_sha256':record['image_sha256'], 'cache_sha256':record['cache_sha256'], 'checkpoint_sha256':sha(weight_path), 'rule':rule, 'precision':'CPU-FP32', 'size':list(ref.shape), 'split':'calibration', 'cases':{}}
with torch.inference_mode():
    cache = model.encode_rgb(rgb_t)
    for row, (mode, label) in enumerate([('shift','偏移'), ('missing','整栋漏标')]):
        seed = config['seed'] + 777 + i * 1009 + 9000001 + mod.MODES.index(mode) * 101
        prior, events = mod.corrupt_mild_85(ids, valid, np.random.default_rng(seed), mode)
        episode = run_lite_episode(model, rgb_t, torch.from_numpy(prior)[None,None], rounds=2, cached_rgb=cache, accept_rule=rule)
        pred = episode['mask'][0,0].bool().numpy()
        first = episode['steps'][0]
        proposal = first['proposed_candidate'][0,0].float().numpy() >= 0.5
        deployed = first['after'][0,0].float().numpy() >= 0.5
        bce_pred = first['candidate_logit'][0,0].float().numpy() >= 0
        candidates = {'bce_candidate_hard_disagreement_pixels':int(((bce_pred != proposal) & valid).sum())}
        for key, output in [('proposal',proposal),('accepted',deployed)]:
            candidates[key+'_repaired'] = int(((output==ref) & ((prior>=.5)!=ref) & valid).sum())
            candidates[key+'_damaged'] = int(((output!=ref) & ((prior>=.5)==ref) & valid).sum())
        p = prior >= 0.5
        repair = (p!=ref)&(pred==ref)&valid
        damage = (p==ref)&(pred!=ref)&valid
        remains = (p!=ref)&(pred!=ref)&valid
        delta = (rgb*0.47).astype('uint8')
        for mask,color in [(repair,(0,255,150)),(damage,(255,66,87)),(remains,(255,170,0))]:
            delta[mask] = color
        scores = [iou(p,ref,valid),iou(pred,ref,valid)]
        result['cases'][mode] = {'prior_iou':scores[0], 'pred_iou':scores[1],'repaired':int(repair.sum()),'damaged':int(damage.sum()),'unrepaired':int(remains.sum()),'seed':seed,'first_round':candidates,'events':events}
        heads = [f'{label}输入  {scores[0]:.2%}',f'V3 纠后  {scores[1]:.2%}','相对公开屋顶参考的修改']
        pics = [outline(rgb,p,valid),outline(rgb,pred,valid),Image.fromarray(delta).resize((416,416),Image.Resampling.NEAREST)]
        for j,(head,pic) in enumerate(zip(heads,pics)):
            draw.text((j*416+8,row*456+6),head,font=font,fill='black')
            canvas.paste(pic,(j*416,row*456+36))
draw.text((8,916),'黄线为轮廓。右列绿色为修好，红色为改坏，橙色为仍未修好的原错像素。',font=note,fill='black')
draw.text((8,946),'BONAI 校准图  '+record['image'].split('/')[-1]+'  |  原生 1024，全图推理后缩放展示',font=note,fill='black')
canvas.save(HERE / '轻量V3实图回放.png')
(HERE/'实图回放来源.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print(result['image'],[(m,d['prior_iou'],d['pred_iou'],d['repaired'],d['damaged']) for m,d in result['cases'].items()])
