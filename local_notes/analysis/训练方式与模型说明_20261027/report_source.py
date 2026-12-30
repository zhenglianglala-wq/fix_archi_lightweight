"""Explain paired supervision using logged public samples and full Chinese names."""
from pathlib import Path
import sys,json,html,hashlib,shutil
import numpy as np
import torch
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'unet_baseline'))
from paired_data import load,batch
sys.path.insert(0,str(HERE.parent/'adaptive_zoom'))
from report_visuals_zh import panel_zh,font
sys.path.insert(0,str(HERE))
from diagnose_report import overlay,with_reference

DEST=ROOT/'纠错/分析/训练方式与模型说明_20261027'
PREVIOUS=ROOT/'纠错/分析/正确屋顶学习排查_20261027'
EXPERIMENT=ROOT/'纠错/实验/roof_evidence_retrain_v1'
LEARNING=ROOT/'纠错/实验/roof_evidence_learning_probe_v1'


def pct(x):return '—' if x is None else f'{x*100:.2f}%'


def main():
    DEST.mkdir(exist_ok=True);torch.set_num_threads(2)
    cfg=json.loads((ROOT/'纠错/数据/paired_data_config.json').read_text());data,_=load(cfg)
    summary=json.loads((EXPERIMENT/'summary.json').read_text());lr=json.loads((LEARNING/'summary.json').read_text())
    dependency=json.loads((EXPERIMENT/'input_dependence.json').read_text())
    metadata=json.loads((ROOT/cfg['source_data_dir']/'data_manifest.json').read_text())
    log=[json.loads(line) for line in (EXPERIMENT/'conditional_baseline/samples.jsonl').read_text().splitlines()]
    rng=np.random.default_rng(20261028);found=False
    for step in range(1,31):
        (images,priors,targets,valid),ledger=batch(data['train'],rng,4,'cpu')
        assert ledger==log[step-1]['pairs'], 'Example must replay a real logged training pair'
        for slot,row in enumerate(ledger):
            if row['variant']==0 and row['actual_changed_valid_pixels']>=1000:
                pos=slot*2;found=True;break
        if found:break
    assert found
    assert torch.equal(images[pos],images[pos+1]) and torch.equal(targets[pos],targets[pos+1])
    assert torch.equal(priors[pos],targets[pos]) and not torch.equal(priors[pos+1],targets[pos+1])
    picture=np.rint(images[pos].permute(1,2,0).numpy()*255).astype(np.uint8)
    reference=targets[pos,0].numpy()>=.5;bad=priors[pos+1,0].numpy()>=.5
    source=metadata['splits']['train']['patches'][row['patch_index']]
    source_text=f"公开训练裁片{row['patch_index']}；真实训练第{step}步；原图{Path(source['image']).name}"
    for number,mask,label in [(1,reference,'未人为改坏的原始标注'),(2,bad,'由同一原标注自动偏移')]:
        path=DEST/f'pair_row_{number}.png'
        panel_zh([('模型看到的彩色影像','两条样本的影像完全相同',picture),
                  ('模型看到的屋顶标注',label+'；粉色',overlay(picture,mask,(255,55,185))),
                  ('模型应当输出的屋顶','两条样本的目标相同；绿色',overlay(picture,reference,(40,225,65)))],
                 path,footer=source_text,width=320)
    rows=[Image.open(DEST/f'pair_row_{i}.png').convert('RGB') for i in [1,2]]
    combined=Image.new('RGB',(rows[0].width,sum(p.height for p in rows)+100),'#eef3f7');draw=ImageDraw.Draw(combined)
    y=0
    for index,picture_row in enumerate(rows):
        text='训练样本一：输入原始屋顶标注，学习保持正确部分' if index==0 else '训练样本二：输入由同一原标注改坏的版本，学习恢复原标注'
        draw.text((12,y+12),text,font=font(22),fill='#203442');combined.paste(picture_row,(0,y+50));y+=picture_row.height+50
    combined.save(DEST/'paired_training.png')
    figure_sources=[{'image':'paired_training.png','split':'train','training_step':step,'pair_slot':slot,
        'source':source,'logged_pair':row,'same_image':True,'same_training_target':True,
        'input_difference':'Original public roof annotation versus its synthetic shifted version',
        'scope':'Exact replay of a pair from the actual training log; no attachment used as training target'}]
    # Reuse already saved predictions; do not retrain or modify experimental records.
    val=data['validation'];index=6;case=len(val['rgb'])+index
    original=val['rgb'][index];reference=val['instances'][index]>0;bad=val['priors'][index,0].astype(bool)
    rgb_prediction=np.load(EXPERIMENT/'rgb_evidence/validation_predictions.npz')['masks'][case]
    correction=np.load(EXPERIMENT/'conditional_baseline/validation_predictions.npz')['masks'][case]
    panel_zh([('公开原始彩色影像','同一固定验证裁片6',original),
              ('人为改错的屋顶标注','粉色；从原标注自动偏移',overlay(original,bad,(255,55,185))),
              ('仅看影像的识别结果','青色输出；绿色公开参考',with_reference(original,rgb_prediction,reference)),
              ('重新训练的纠错结果','青色输出；绿色公开参考',with_reference(original,correction,reference)),
              ('公开原始屋顶标注','绿色；暂作学习和评分参考',overlay(original,reference,(40,225,65)))],
             DEST/'prediction_names.png',footer='这些是已保存的真实预测；本图没有重新训练。公开原始标注也可能有错误，不能当成绝对真值。',width=320)
    figure_sources.append({'image':'prediction_names.png','split':'validation','patch':index,'case':case,
        'source':metadata['splits']['validation']['patches'][index],
        'prediction_files':['纠错/实验/roof_evidence_retrain_v1/rgb_evidence/validation_predictions.npz',
                            '纠错/实验/roof_evidence_retrain_v1/conditional_baseline/validation_predictions.npz']})
    modelcards=''
    descriptions=[
        ('旧版标注纠错模型','旧纠错基线','彩色影像＋待纠正的屋顶标注','同款U-Net，使用ResNet18提取特征。此前保存的纠错基线；原始标注与人为改错标注成对训练。'),
        ('重新训练的标注纠错模型','本轮条件纠错','彩色影像＋待纠正的屋顶标注','仍是同款U-Net，并未换成另一种架构。上轮从预训练影像特征和新初始化的解码器重新训练，共1600步；原始/人为改错样本成对进入训练。'),
        ('仅看影像的屋顶识别模型','独立影像学习器','只输入彩色影像，不输入任何屋顶标注','仍是同款U-Net，但输入由四通道改成三通道。原始屋顶标注只用作学习目标，用于单独排查影像识别能力；它本身不执行输入标注纠错。')]
    for name,legacy,inputs,description in descriptions:
        modelcards+=f'<article><h3>{name}</h3><p>旧报告名称：“{legacy}”。</p><p><strong>输入：</strong>{inputs}。<strong>输出：</strong>屋顶区域。</p><p>{description}</p></article>'
    metricrows=''
    for name,key in [('旧版标注纠错模型','旧纠错基线'),('重新训练的标注纠错模型','本轮条件纠错')]:
        scores=dependency['results'][key]['normal']
        metricrows+=f"<tr><td>{name}</td><td>{pct(scores['clean']['roof_iou'])}</td><td>{pct(scores['dirty']['roof_iou'])}</td></tr>"
    rgbrows=''
    for stage,record in [('首轮1600步内选中的权重',summary['arms']['rgb_evidence']),
                         ('沿用原学习率，续训到3200步',lr['arms']['same_lr']),
                         ('学习率降为十分之一，续训到3200步',lr['arms']['lower_lr'])]:
        rgbrows+=f"<tr><td>{stage}</td><td>{pct(record['train_all']['clean']['roof_iou'])}</td><td>{pct(record['validation']['clean']['roof_iou'])}</td></tr>"
    page=f'''<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>训练方式与模型名称说明</title>
    <style>*{{box-sizing:border-box}}body{{margin:0 auto;padding:26px 18px;max-width:1250px;font:17px/1.75 -apple-system,sans-serif;color:#203442;background:#f2f5f8}}h1,h2,h3{{line-height:1.4}}h1{{font-size:29px}}h2{{font-size:23px}}h3{{font-size:20px}}section,article{{background:white;padding:22px;border-radius:12px;margin:20px 0}}article{{background:#eef4f8}}.answer{{border-left:5px solid #2681ad}}.table-scroll{{max-width:100%;overflow-x:auto;border:1px solid #d9e1e8;border-radius:8px}}table{{width:100%;min-width:860px;border-collapse:collapse;font-size:16px}}th,td{{padding:13px 16px;text-align:left;border-bottom:1px solid #d9e1e8;white-space:nowrap;word-break:keep-all}}th:first-child,td:first-child{{min-width:240px}}img{{display:block;width:100%;height:auto}}.note{{font-size:15px;color:#536575}}.flow{{background:#edf4f8;padding:16px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere;font:inherit}}a{{color:#086f9f}}li{{margin:9px 0}}</style></head><body>
    <h1>训练方式与模型名称说明</h1>
    <section class="answer"><h2>之前是不是按你画的方式训练？</h2><p><strong>是。旧版和重新训练的标注纠错模型，都是同一张影像配两份标注：原始屋顶标注，以及由它自动改坏的屋顶标注；两份样本成对放进同一批次训练。</strong></p>
    <p>每批4条样本，由2组成对样本组成；原始标注输入2条，人为改错标注输入2条。每一对使用完全相同的影像、学习目标和翻转操作。改动的是屋顶标注，影像本身没有被偏移。</p>
    <div class="flow">同一张彩色影像＋原始屋顶标注 → 同一个纠错模型 → 应输出原始屋顶标注
同一张彩色影像＋人为改错的屋顶标注 → 同一个纠错模型 → 也应输出原始屋顶标注</div>
    <p><strong>“一起训练”是两条成对样本进入同一批次，不是把两份标注同时作为单条样本的两个输入。</strong>使用模型时只需一张影像和一份待纠正标注。</p>
    <p>现有标准纠错基线让两种输入都对照原始标注计算屋顶区域损失，学习保持、补标和删标。它没有接收“这条正确/这条错误”的类别提示，也没有专门比较两条样本特征的对比学习模块。数据配对方式符合你的图；但数据成对不等于已经学会识别和纠正错误。</p>
    <p class="note">当前“正确”指未被人为改坏的公开原始标注，暂作训练参考。它本身也可能有错，目前没有新增人工核准标注。此前扩展实验做过保留/补标/删标辅助分支，本轮标准基线重训没有接入该分支。</p></section>
    <section><h2>真实训练样本：原始标注与它的改错版本</h2><img src="paired_training.png"><p>这组样本从实际训练日志重放，影像和目标逐像素一致。粉色是模型收到的标注，绿色是它应学会输出的标注。第二条样本只把标注偏移，目标保持不动。</p></section>
    <section><h2>字母和输入名称分别是什么意思？</h2><ul>
    <li>旧文档中的 <strong>A</strong>：<strong>输入给纠错模型的屋顶标注</strong>。它可以是原始标注，也可以是人为改错后的标注；不是模型名称，不专指正确标注。</li>
    <li>旧文档中的 <strong>H</strong>：<strong>训练和评分使用的参考屋顶标注</strong>，本轮就是未人为改坏的公开原始标注。</li>
    <li>旧称“正常输入”：<strong>彩色影像＋未人为改坏的原始屋顶标注</strong>。用于检查模型会不会把原来正确的部分改坏。</li>
    <li>旧称“错误输入”：<strong>同一彩色影像＋由原始标注自动改坏的屋顶标注</strong>。包括偏移、局部缺损、整栋漏标及混合改动，用于检查模型能否修复。</li></ul>
    <p>后续图表使用这些中文全称，不再用单个字母指代。影像、输入屋顶标注、参考屋顶标注会分别说明。</p></section>
    <section><h2>报告里这些模型是什么？</h2><p><strong>它们都基于U-Net，使用ResNet18作为提取影像特征的部分。</strong>区别是是否接收屋顶标注，以及来自哪一次训练，不是三个不同的论文模型。</p>{modelcards}
    <p>“沿用原学习率续训”和“降低学习率续训”是仅看影像的屋顶识别模型的两种训练设置，不是两种新架构。PointRend保持停用，放大、频率、注意力和结构分支未加入本轮训练。</p></section>
    <section><h2>标注纠错模型的评分，应该怎么读？</h2><p>交并比＝模型输出与参考屋顶标注的交集面积÷并集面积。两列始终使用同一份参考屋顶标注；差别只在输入给模型的屋顶标注有没有被人为改坏。</p>
    <p class="note">表格较宽时可横向滑动；模型名称保持横排。</p><div class="table-scroll"><table><thead><tr><th>标注纠错模型</th><th>输入原始标注后的输出交并比</th><th>输入人为改错标注后的输出交并比</th></tr></thead><tbody>{metricrows}</tbody></table></div>
    <p>第一列分数用于检查是否乱改原始标注；第二列用于检查纠错结果。它们都不是“判断一条标注属于正确还是错误”的分类准确率。</p></section>
    <section><h2>仅看影像的屋顶识别模型，单独评分</h2><p>这个模型不接收屋顶标注，所以不再把它分成“正常输入”和“错误输入”两列。训练时看影像，原始屋顶标注只作学习目标；使用时只看影像。</p>
    <div class="table-scroll"><table><thead><tr><th>同一架构的训练阶段</th><th>完整训练集屋顶交并比</th><th>地理留出验证集屋顶交并比</th></tr></thead><tbody>{rgbrows}</tbody></table></div>
    <p>它用于排查影像识别能力，不替代用户提出的成对标注纠错训练。两个表的输入任务不同，不能直接相减当成模块收益。</p></section>
    <section><h2>用全称解释原来的预测图</h2><img src="prediction_names.png"><p>青色＝模型输出；绿色＝公开参考屋顶标注；粉色＝输入给纠错模型的人为改错标注。这里“仅看影像的识别结果”对应<strong>仅看影像的屋顶识别模型</strong>，“重新训练的纠错结果”对应<strong>重新训练的标注纠错模型</strong>。两者都没有加入放大模块。</p></section>
    <section><h2>来源与本次改动</h2><p>全部数值和预测来自此前已完成实验；本次只补充解释、重放真实训练配对样本并改善表格，不重新训练、不改评分、不改原始实验记录。40张训练影像、8张验证影像，公开屋顶标注监督，未使用官方测试集。</p>
    <p><a href="sources.json">图片逐项来源</a> · <a href="../正确屋顶学习排查_20261027/index.html">保留的原始排查报告</a></p></section></body></html>'''
    (DEST/'index.html').write_text(page)
    (DEST/'sources.json').write_text(json.dumps(figure_sources,ensure_ascii=False,indent=2)+'\n')
    shutil.copyfile(HERE/'explain_training_report.py',DEST/'report_source.py')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DEST.iterdir()
              if p.is_file() and not p.name.startswith('._') and p.name not in ['.DS_Store','artifact_hashes.json']}
    (DEST/'artifact_hashes.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('Report',DEST);print('Exact logged pair:',step,row)


if __name__=='__main__':main()
