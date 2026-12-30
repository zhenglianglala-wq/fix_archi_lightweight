from pathlib import Path
import re,json,csv
D=Path(__file__).resolve().parent
report=D/'复盘.md'
data=report.read_text()
rows=list(csv.DictReader((D/'paired.csv').open(encoding='utf-8-sig')))
tab=['|干预位置|偏移|缺损|漏栋|混合|保持|四类平均|相对完整 CRM 的差值与 95% 区间|','|---|---:|---:|---:|---:|---:|---:|---:|']
for a,z in zip(rows,['原始输入','完整 CRM','偏移置零','编码入口标注置零','最终预测头标注置零']):
 values='|'.join('%.2f'%float(a[k]) for k in ['shift','partial','missing','mixed','clean','macro'])
 tab.append('|'+z+'|'+values+'|%.2f [%.2f, %.2f]|'%tuple(float(a[x]) for x in ['delta_macro','ci_low','ci_high']))
tab.append('\n**最值得保留的是输入标注与 RGB 的早期联合编码，以及最终预测头直接看到原始标注。** 偏移也有帮助，幅度小得多。保持两条输入路径、先简化位移模块的实验优先级更高。')
data=data.replace('PAIRED_TABLE','\n'.join(tab))
history=next(D.glob('raw/roof_correction/lightweight/bench*/runs/sota_cas*/history.jsonl'))
h=[json.loads(l) for l in history.read_text().splitlines()];b=max(h,key=lambda x:x['score']);a=h[-1]
summary=f"""**GPU1 运行快照**　[SSH 记录](status.txt) · [逐轮记录]({history.relative_to(D)})。CascadePSP 约 42.01M，超过轻量预算。最新已写完第 {a['epoch']} 轮，验证 {100*a['val_corrupted_iou']:.2f}% / 保持 {100*a['val_clean_iou']:.2f}%。按脚本分数暂优第 {b['epoch']} 轮，验证 {100*b['val_corrupted_iou']:.2f}% / 保持 {100*b['val_clean_iou']:.2f}%。尚无 1024 审核。第 10、20、30 轮分别为 83.19、84.29、85.32，同轮 CRM 为 80.31、82.17、83.06。三处领先一致，仍有容量、预训练和算力差异。下一项为 SegRefiner。"""
data=data.replace('## 1　三个容易误判的比较',summary+'\n\n## 1　三个容易误判的比较')
data=data.replace('2026-12-14 ·','2026-12-14 ·')
data+='\n### 复核范围\n\n检索工作站 lightweight、旧 SOTA、R18、M4 与主干对照目录，并补回本地进阶 M4 档案。54 条有记录的运行目录，48 份结果文件，含重复归档和仅评估记录。排除冒烟结果。另查 Atomic 失败日志。脚本 [review.py](review.py) 对 322 个汇总块复算四类均值和净修好数。未逐一重跑全部权重。旧日志和源码代表读取时版本，历史数据缺失处没有补造分数。交互表通过脚本与链接检查，未做浏览器像素级验收。\n'
for f in re.findall(r'\]\(([^)]+)\)',data):
 if not f.startswith('http'):assert (D/f).exists(),f
assert 'PAIRED_TABLE' not in data
report.write_text(data)
print(summary);print(*tab,sep='\n')
