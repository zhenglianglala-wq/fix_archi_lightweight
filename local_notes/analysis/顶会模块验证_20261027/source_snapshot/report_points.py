"""Chinese evidence report with real masks, failures, point locations and replay QA."""
from pathlib import Path
from collections import Counter
import sys,json,html,hashlib,shutil
import numpy as np
import torch
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE));from point_model import PointCorrector
sys.path.insert(0,str(HERE.parent/'unet_baseline'));sys.path.insert(0,str(ROOT/'roof_segmentation'));sys.path.insert(0,str(HERE.parent/'adaptive_zoom'))
from paired_data import load,validation_cases
from report_visuals_zh import panel_zh
from metrics import pixel_counts,scores_from_counts
from minimal_data import sha256,write_json

def overlay(rgb,mask,color):
    image=rgb.copy();image[mask&~binary_erosion(mask,border_value=0)]=color;return image
def error_image(rgb,mask,h,valid):
    image=rgb.copy();image[mask&~h&valid]=[255,65,65];image[~mask&h&valid]=[50,220,255];return image
def load_model(folder):
    checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    m=PointCorrector(enabled=checkpoint['config']['enabled'],**checkpoint['config']['model']);m.load_state_dict(checkpoint['model']);return m.eval(),checkpoint
def replay(m,rgb,a,trace=False):
    ti=torch.from_numpy(rgb.transpose(2,0,1).copy())[None].float()/255;ta=torch.from_numpy(a.copy())[None,None].float()
    with torch.inference_mode():return m(ti,ta,return_trace=trace)

def main():
    torch.set_num_threads(4);out=ROOT/'纠错/分析/顶会模块验证_20261027'
    if out.exists():raise FileExistsError('Keep report versions: '+str(out))
    out.mkdir();gallery=out/'gallery';gallery.mkdir()
    folders={'匹配U-Net对照':ROOT/'纠错/实验/point_refinement_v1/matched_unet',
             '点头直接接收原A':ROOT/'纠错/实验/point_refinement_v1/point_refiner',
             '点头继承粗纠错结果':ROOT/'纠错/实验/point_refinement_coarse_prior_v1/point_refiner'}
    reports={s:json.loads((p/'report.json').read_text()) for s,p in folders.items()}
    masks={s:np.load(p/'predictions.npz')['masks'].astype(bool) for s,p in folders.items()}
    cfg=json.loads((ROOT/'纠错/数据/paired_data_config.json').read_text());data,manifest=load(cfg);val=data['validation'];cases=validation_cases(val,cfg['seed'])
    metadata=json.loads((ROOT/cfg['source_data_dir']/'data_manifest.json').read_text())['splits']['validation']['patches']
    assert len({r['sample_stream_sha256'] for r in reports.values()})==1
    assert len({r['common_initial_state_sha256'] for r in reports.values()})==1
    metrics_check={};percase={s:json.loads((p/'per_case.json').read_text()) for s,p in folders.items()}
    for name,pred in masks.items():
        counts={k:Counter() for k in ['clean','dirty']}
        for j,case in enumerate(cases):
            i=case['index'];kind='clean' if case['mode']=='clean' else 'dirty';counts[kind].update(pixel_counts(val['instances'][i]>0,pred[j],val['valid'][i].astype(bool)))
        for kind in counts:
            assert abs(scores_from_counts(counts[kind])['roof_iou']-reports[name]['validation'][kind]['output_iou'])<1e-12
        metrics_check[name]=True
    # A paired geography bootstrap on the existing model-selection validation data.
    group_counts={s:{} for s in folders}
    for s,rows in percase.items():
        for row in rows:
            group=metadata[row['patch']]['group'];kind='clean' if row['mode']=='clean' else 'dirty'
            group_counts[s].setdefault(group,{k:Counter() for k in ['clean','dirty']})[kind].update(row['counts'])
    groups=sorted(group_counts[next(iter(folders))]);rng=np.random.default_rng(20261027);draws={s:{k:[] for k in ['clean','dirty']} for s in folders if s!='匹配U-Net对照'}
    for _ in range(2000):
        sample_groups=rng.choice(groups,len(groups),replace=True);values={}
        for s in folders:
            values[s]={}
            for kind in ['clean','dirty']:
                counts=Counter()
                for g in sample_groups:counts.update(group_counts[s][g][kind])
                values[s][kind]=scores_from_counts(counts)['roof_iou']
        for s in draws:
            for kind in draws[s]:draws[s][kind].append(100*(values[s][kind]-values['匹配U-Net对照'][kind]))
    ci={s:{kind:np.percentile(draw,[2.5,97.5]).tolist() for kind,draw in entries.items()} for s,entries in draws.items()}
    write_json(out/'comparison.json',{'arms':reports,'bootstrap_ci95_pp_vs_matched_control':ci,'scope':'paired 8 geography validation groups, 2000 resamples; same selection set, not independent confirmation'})
    # Fixed shift example of the user's discussed public image, plus normal-input harm.
    sources=[]
    for j,label in [(70,'固定偏移示例'),(6,'正常输入误改示例')]:
        case=cases[j];i=case['index'];rgb=val['rgb'][i];h=val['instances'][i]>0
        columns=[('原始影像',label,rgb),('输入屋顶标注','粉线：已有A',overlay(rgb,case['prior']>=.5,(255,60,180)))]
        for s in folders:
            columns.append((s,f"纠后IoU {100*(percase[s][j]['roof_iou'] or 0):.2f}%",overlay(rgb,masks[s][j],(40,230,255))))
        columns.append(('公开参考H','绿线：名义监督，可能有误差',overlay(rgb,h,(60,255,90))))
        filename=f'case{j}_中文纠错对照.png';panel_zh(columns,gallery/filename,width=250,footer='粉线=输入，青线=纠错输出，绿线=公开参考。本图为固定开发样例，未按提升大小选择；没有新增人工真值。')
        sources.append({'figure':filename,'case':j,'selection':'fixed public case, shift or normal input','source':metadata[i]})
    model,checkpoint=load_model(folders['点头继承粗纠错结果']);case=cases[70];i=case['index'];rgb=val['rgb'][i]
    result=replay(model,rgb,case['prior'],True);columns=[]
    for layer,coords in zip(result['trace'],result['point_coordinates']):
        image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
        color=(255,215,35) if layer['kind']=='global_regular_seed' else (255,80,60)
        for x,y in coords[0].numpy():draw.point((min(255,int(x*256)),min(255,int(y*256))),fill=color)
        columns.append((f"{layer['size'][0]}×{layer['size'][1]} 点场",f"{'全图规则种子' if layer['kind']=='global_regular_seed' else '不确定位置细化'}：{layer['points']}点",np.asarray(image)))
    panel_zh(columns,gallery/'全图点场与细化位置.png',footer='所有点均由RGB+A产生的特征和预测确定，不读取参考H。黄色为规则种子，红色为细化查询；点场插值用于纠错残差，不是影像超分。')
    sources.append({'figure':'全图点场与细化位置.png','case':70,'source':metadata[i],'trace':result['trace'],'reference_used_for_point_selection':False})
    # Worst module-minus-control case per input condition.
    bad_images=[];target='点头继承粗纠错结果';mode_names={'clean':'正常','shift':'偏移','partial':'局部缺损','missing':'整栋漏标','mixed':'混合'}
    for mode in mode_names:
        eligible=[j for j,c in enumerate(cases) if c['mode']==mode and all(percase[s][j]['roof_iou'] is not None for s in ['匹配U-Net对照',target])]
        j=min(eligible,key=lambda j:percase[target][j]['roof_iou']-percase['匹配U-Net对照'][j]['roof_iou']);i=cases[j]['index'];rgb=val['rgb'][i];h=val['instances'][i]>0
        delta=100*(percase[target][j]['roof_iou']-percase['匹配U-Net对照'][j]['roof_iou'])
        file=gallery/f'失败_{mode}.png';panel_zh([
            ('输入A',f"{mode_names[mode]}，case{j}",overlay(rgb,cases[j]['prior']>=.5,(255,60,180))),
            ('匹配U-Net对照','青线：对照纠后范围',overlay(rgb,masks['匹配U-Net对照'][j],(40,230,255))),
            ('点头继承粗纠错结果',f'相对对照 {delta:+.2f}个百分点',overlay(rgb,masks[target][j],(40,230,255))),
            ('相对参考的错误','红色=多标，青色=漏标',error_image(rgb,masks[target][j],h,val['valid'][i].astype(bool)))
        ],file,footer='该输入类别中，选择点纠错模块相对匹配对照最差的案例。参考仅用于事后评价。')
        bad_images.append(Image.open(file).convert('RGB'));sources.append({'figure':file.name,'case':j,'selection':'lowest point-head minus matched-control IoU per condition','source':metadata[i]})
    stacked=Image.new('RGB',(bad_images[0].width,sum(im.height for im in bad_images)),'white');y=0
    for im in bad_images:stacked.paste(im,(0,y));y+=im.height
    stacked.save(gallery/'各类最差变化案例.png');write_json(gallery/'sources.json',sources)
    # No-H native replay after checkpoint serialization, against real saved MPS masks.
    replay_check=[]
    for name,folder in folders.items():
        m,saved=load_model(folder)
        for j in [6,70,134,198,262]:
            c=cases[j];i=c['index'];o=replay(m,val['rgb'][i],c['prior']);mask=o['logits'].sigmoid().numpy()[0,0]>=.5
            diff=int((mask!=masks[name][j]).sum());assert diff<=2,(name,j,diff)
            replay_check.append({'model':name,'case':j,'cpu_vs_mps_mask_difference_pixels':diff,'reference_supplied':False})
    write_json(out/'verification.json',{'score_recomputation':metrics_check,'same_initial_state_and_sample_stream':True,'geography_disjoint':not set(manifest['splits']['train']['groups'])&set(manifest['splits']['validation']['groups']),
                                      'native_no_H_replays':replay_check,'functional_tests':7,'new_model_parameters':reports[target]['new_point_head_parameters']})
    lines=['明确基线：SMP U-Net/ResNet18，RGB+已有标注A输入的纠错器；不是单独RGB分割训练。',
           '本轮两组U-Net均可训练，同一B初始检查点、同样正常/错误1:1成对数据、400步预算、同一优化器和点采样辅助BCE；只切换点头/点场。',
           'PointRend式适配：细粒度特征+粗预测，三层64通道共享MLP输出残差，全图32×32规则种子及64/128/256不确定位置细化。14018新增参数，不是完整论文复现。',
           '额外消融：原A仍进入U-Net，仅将点头的直接掩膜条件由原A替换为粗纠错概率；复用哈希一致的原匹配对照。',
           '40训练图/8验证图/320验证输入，公开名义H与合成错误，无新增人工真值，无官方test，不称SOTA。']
    for name,r in reports.items():
        c=r['validation']['clean'];d=r['validation']['dirty'];lines.append(f"{name}：选{r['best_step']}步，正常纠后IoU {100*c['output_iou']:.3f}%，错误纠后IoU {100*d['output_iou']:.3f}%，修复原错 {100*d['repair_recall']:.2f}%，修改精确率 {100*d['edit_precision']:.2f}%，净修好{d['net_errors_removed']}像素。")
    lines+=['PointRend原文：https://arxiv.org/html/1912.08193v2','原论文与候选方法核对见：纠错/分析/顶会模块选择_20261027/选型依据.txt',
            '首次点头相对其自身粗输出：修好20448像素、改坏30334像素，86.13%的改坏回到错误A；这支持捷径假设，但直接A通道的因果作用需看单因素消融。',
            '增益置信区间见comparison.json；该区间来自已用于选步数的开发地理组，不能当独立泛化确认。保留正常损伤、失败和未获增益情况。']
    (out/'报告.txt').write_text('\n'.join(lines)+'\n')
    esc=html.escape;page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>U-Net纠错：顶会点纠错机制验证</title><style>body{font:17px system-ui;max-width:1500px;padding:20px;margin:20px auto;line-height:1.65;color:#17232c}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}img{width:100%;height:auto}pre{white-space:pre-wrap}.note{background:#fff3da;padding:15px}</style><h1>U-Net纠错：PointRend式模块验证</h1><pre>'+esc('\n'.join(lines[:5]))+'</pre>'
    page+='<p class="note">评价纠错本身：所有输出都与不变公开屋顶参考H比较。输入错误标注原始IoU为50.2684%；不是RGB独立分割成绩。</p><table><tr><th>模型</th><th>选中步</th><th>正常纠后IoU</th><th>错误纠后IoU</th><th>原错修复率</th><th>修改精确率</th><th>错误边界F1（2px）</th><th>净修好像素</th></tr>'
    for name,r in reports.items():
        c=r['validation']['clean'];d=r['validation']['dirty'];page+=f"<tr><td>{esc(name)}</td><td>{r['best_step']}</td><td>{100*c['output_iou']:.3f}%</td><td>{100*d['output_iou']:.3f}%</td><td>{100*d['repair_recall']:.2f}%</td><td>{100*d['edit_precision']:.2f}%</td><td>{100*d['boundary_f1_2px']:.3f}%</td><td>{d['net_errors_removed']}</td></tr>"
    page+='</table><h2>固定偏移示例</h2><img src="gallery/case70_中文纠错对照.png"><h2>正常标注输入的误改</h2><img src="gallery/case6_中文纠错对照.png"><h2>全图点场，实际查询位置</h2><img src="gallery/全图点场与细化位置.png"><h2>每类最差变化案例</h2><img src="gallery/各类最差变化案例.png"><h2>判断与边界</h2><pre>'+esc('\n'.join(lines[5:]))+'</pre>'
    page+='<p>原文：<a href="https://arxiv.org/html/1912.08193v2">PointRend（CVPR 2020）</a>；候选：<a href="https://arxiv.org/html/2111.13673v1">Mask Transfiner（CVPR 2022）</a>、<a href="https://arxiv.org/abs/1708.02002">Focal Loss（ICCV 2017，损失机制）</a>。后二者本轮未加入。全部图示有gallery/sources.json来源记录。</p></html>'
    (out/'index.html').write_text(page);post=out/'source_snapshot';post.mkdir()
    shutil.copyfile(Path(__file__),post/Path(__file__).name)
    write_json(out/'artifact_hashes.json',{str(p.relative_to(out)):sha256(p) for p in out.rglob('*') if p.is_file() and not p.name.startswith('._')})
    print('\n'.join(lines))

if __name__=='__main__':main()
