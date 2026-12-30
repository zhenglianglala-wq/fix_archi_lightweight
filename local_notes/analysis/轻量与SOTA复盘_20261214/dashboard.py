from pathlib import Path
import csv,json,html,base64
import numpy as np
D=Path(__file__).resolve().parent
def load(name):return list(csv.DictReader((D/name).open(encoding='utf-8-sig')))
def enc(f):return base64.b64encode(f.read_bytes()).decode()
def q(s):return html.escape(s,quote=True)
rows=load('metrics.csv')
allruns=load('runs.csv')
picks=[]
for a in rows:
 k=a['key']
 if not k.startswith('audit_1024') or not (k.endswith(('_gated','_calibrated')) or k=='audit_1024'):continue
 n=a['model']
 if n.startswith('v0') and ('iou76' not in a['folder'] or n.endswith('heavy_ref')):continue
 def find(key):return next((v for v in rows if v['folder']==a['folder'] and v['model']==n and v['key']==key),{})
 direct=find(k.replace('_calibrated','_direct').replace('_gated','_nogate'))
 whu,inria=[find(k.replace('1024',x)) for x in ['whu_512','inria_1024']]
 a['whu']=whu.get('final','');a['inria']=inria.get('final','')
 a['mean']=sum(float(x['final']) for x in (a,whu,inria))/3 if whu and inria else None
 a['cleanMin']=min(float(x['clean']) for x in (a,whu,inria) if x)
 a['raw']=direct.get('final','');a['rawclean']=direct.get('clean','')
 a['gain']=float(a['final'])-float(a['input']) if a['input'] else None
 a['M']=int(a['params'])/1e6 if a['params'] else None
 a['group']='main' if a['input']=='75.2916' else 'other'
 a['report']=str(next((D/'raw').glob('**/'+a['folder']+'/runs/'+n+'/final_report.json')).relative_to(D))
 for key in ('repaired','damaged','net'):a[key]=int(a[key])/1e6
 if 'r6_champion' in n or n.startswith(('p5_','p6_','branch_a_','q1_','q2_','q3_')):a['data']='旧三库'
 elif n.startswith(('q4_','bgpeel','pure_bgpeel','physaero','breakout')):a['data']='单库原生'
 elif n.startswith(('sota_crm','v2_lite','v3_dual','v4_plus','v5_plus','v6_plus','raw_over','v1_lite')):a['data']='单库裁片'
 elif n.startswith('raw_vmamba'):a['data']='旧权重复评'
 else:a['data']='旧口径'
 picks.append(a)
curves={}
for r in load('epochs.csv'):
 if r['model'].startswith(('sota_crm','sota_cascade','raw_overlock')):
  curves.setdefault(r['model'].split('_')[1],[]).append([int(r['epoch']),float(r['val_corrupted_iou'])*100,float(r['val_clean_iou'])*100])
review=[json.loads(l) for l in (D/'replay/replay.jsonl').read_text().splitlines() if '"audit"' in l]
cases=[]
for r in review:
 i=r['i'];x=np.load(D/'replay'/f'crm_{i}.npz')
 y=np.where(x['valid'],x['pred'].astype(np.uint8)+2*x['ref'].astype(np.uint8),0).astype(np.uint8)
 yy,xx=np.where(y); assert len(xx)
 match=next(row for row in load('cases.csv') if row['model'].startswith('q4_') and int(row['idx'])==i)
 pic=next((D/'raw').glob('**/q4_*/visual*/'+match['image_file']))
 cases.append(dict(id=i,src=r['source']['image'],mode=r['source']['mode'],ini=r['original']['iou'],crm=r['base']['iou'],q4=float(match['pred_iou']),fixed=r['base']['repair'],bad=r['base']['damage'],panel=str(pic.relative_to(D)),mask=base64.b64encode(np.packbits(((y.reshape(-1,1)>>[1,0])&1).astype(np.uint8)).tobytes()).decode()))
body=r"""<!doctype html><html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>屋顶纠错 · 复盘</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#112b3a;font:15px/1.55 -apple-system,BlinkMacSystemFont,sans-serif;font-variant-numeric:tabular-nums}main{width:min(1480px,96%);margin:auto;padding:36px 8px 80px}h1{font-size:32px;margin:5px 0 12px;letter-spacing:-1px}h2{font-size:21px;margin:0 0 10px}small,p{color:#506072}article{padding:22px;background:white;border:1px solid #dae3e7;border-radius:14px;margin:14px 0 24px;min-width:0}button,select{font:inherit;background:#fff;border:1px solid #cad5da;padding:6px 11px;border-radius:6px;cursor:pointer;color:#15354b}button.sel{background:#005e5d;color:white}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:12px 0}a{color:#006a71;text-decoration:none}a:hover{text-decoration:underline}.scroll{overflow:auto;max-height:70vh}table{border-collapse:separate;border-spacing:0;width:100%;font-size:13px;text-align:right;white-space:nowrap}th,td{padding:8px;border-bottom:1px solid #ecf0f1}th{position:sticky;top:0;background:#eff5f7;cursor:pointer;z-index:2}td:first-child,th:first-child{position:sticky;left:0;text-align:left;z-index:1;background:white}th:first-child{z-index:3;background:#eff5f7}tr:hover td{background:#f4fafa}.bad{color:#b23c19}.good{color:#047569;font-weight:650}.grid{display:grid;grid-template-columns:1.05fr 1fr;gap:20px}svg{width:100%;font:12px sans-serif}canvas{width:100%;max-width:430px;background:#101d2e;image-rendering:pixelated}img{width:100%}.stats{display:flex;gap:15px;flex-wrap:wrap}b{color:#005e5d}.stats b{font-size:23px;display:block}code{overflow-wrap:anywhere;font-size:12px}@media(max-width:900px){.grid{grid-template-columns:1fr}article{padding:13px}td:first-child{max-width:155px;white-space:normal;overflow-wrap:anywhere}}
</style><main><small>2026.12.14　/　BONAI 开发审核　/　公开标注合成错误</small>
<h1>纠错效果，先看相同输入</h1>
<p>四类错误先逐类汇总像素交并比，再等权平均。保持率单列，红色表示低于 98%。点击列头排序、模型名打开原始报告。外库空白表示未测。</p>
<article><h2>01　审核对照</h2>
<nav><select id="filter"><option value=main>同输入 75.29%</option><option value=three>同输入且有三库审核</option><option value=other>其他输入或旧协议</option><option value=all>全部（可能跨协议）</option></select>
<label><input id="lite" type=checkbox> 参数 &lt; 20M</label><label><input id="passed" type=checkbox> 已测各库保持均 ≥ 98%</label><span id="count"></span></nav>
<div class="scroll"><table id="table"></table></div><p>单位为百分数，增益为百分点，参数与像素为百万。直接列为直出或无门控。旧三库指历史训练数据，其中 Inria 训练源为 512。单库原生和单库裁片指 BONAI 训练分辨率，均在原生 1024 审核。多库均值取三库等权平均。历史汇总保留不同训练条件。</p></article>
<div class="grid"><article><h2>02　谁修得多，谁误改少</h2><p>同输入审核，沿右下方向净修好数增加。悬停查看模型。</p><div id="scatter"></div></article>
<article><h2>03　当前基线训练进度</h2><p>仅 BONAI 512 裁片验证。CascadePSP 尚未出 1024 审核结果。</p><div id="chart"></div><nav id="lines"></nav></article></div>
<article><h2>04　Q4 失败例与 CRM 同图回放</h2><nav id="buttons"></nav><div id="info"></div><div class="grid"><div><p>工作站 Q4 原始拼图，点击放大</p><a id="large"><img id="qpic"></a></div><div><p>CRM 本机全精度重放　<span style="color:#0b907d">■ 正确屋顶</span>　<span style="color:#e45441">■ 误补</span>　<span style="color:#5784e2">■ 漏掉</span></p><canvas id="cv" width=1024 height=1024></canvas></div></div><p>预先选取 Q4 失败例，按相同影像、种子与有效区复核。个例不能估算总体比例。CRM 采用第 57 轮权重、原始校准阈值与 CPU 全精度。工作站正式指标见上表。</p></article>
<footer><a href="metrics.csv">逐模式数据</a>　<a href="epochs.csv">训练历史</a>　<a href="runs.csv">证据清单</a>　<a href="cases.csv">原图索引</a>　<a href="band_ceiling.json">边界实验</a></footer></main><script>
const rows=ROWS, curves=CURVES,cases=CASES;
const $=x=>document.getElementById(x), f=x=> x==null||x===''?'—':(+x).toFixed(2);
const cols={model:'模型',data:'训练',M:'参数',input:'输入',final:'审核 ↓',gain:'增益',clean:'保持',shift:'偏移',partial:'缺损',missing:'漏栋',mixed:'混合',bf1:'边界 F1',edit_precision:'修改精度',repaired:'修好',damaged:'误改',net:'净修好',raw:'直接',rawclean:'直接保持',whu:'WHU',inria:'Inria',mean:'三库均值',cleanMin:'最低保持'};
let sort='final',dir=-1;
function show(){
 const mode=$('filter').value;
 let t=rows.filter(r=>(mode==='all'||mode===r.group||(mode==='three'&&r.group==='main'&&r.mean))&&(!$('lite').checked||r.M&&r.M<20)&&(!$('passed').checked||r.cleanMin>=98));
 t.sort((a,b)=>dir*(['data','model'].includes(sort)?a[sort].localeCompare(b[sort]):(+a[sort]-b[sort])));
 $('count').innerText=t.length+' 条';$('table').innerHTML='<thead><tr>'+Object.entries(cols).map(([k,v])=>'<th onclick="order(\''+k+'\')">'+v.replace(' ↓','')+(k===sort?(dir>0?' ↑':' ↓'):'')+'</th>').join('')+'</tr></thead>'+t.map(r=>'<tr>'+Object.keys(cols).map(k=>'<td class="'+(['clean','cleanMin','rawclean'].includes(k)&&r[k]&&+r[k]<98?'bad':k==='final'?'good':'')+'">'+(k==='model'?'<a href="'+r.report+'">'+r[k]+'</a>':k==='data'?r[k]:f(r[k]))+'</td>').join('')+'</tr>').join('')
}
function order(k){dir=k===sort?-dir:-1;sort=k;show()}
for(let x of ['filter','lite','passed'])$(x).onchange=show;show();
function plot(id,xmax,ymin,ymax,xstep,ystep,xlab,ylab,draw){
 const x=z=>40+z*497/xmax, y=z=>260-(z-ymin)*226/(ymax-ymin);
 let s='<svg viewBox="0 0 570 310" role="img"><text x="36" y="16">'+ylab+'</text><text x="465" y="303">'+xlab+'</text>';
 for(let i=0;i<=xmax;i+=xstep)s+='<text x="'+x(i)+'" y="280">'+i+'</text>';
 for(let i=ymin;i<=ymax;i+=ystep)s+='<path d="M40 '+y(i)+'h497" stroke="#e2e9ed"/><text x="12" y="'+(y(i)+4)+'">'+i+'</text>';
 $(id).innerHTML=s+draw(x,y)+'</svg>'
}
plot('scatter',30,0,20,5,5,'修好 / 百万','误改 / 百万',(x,y)=>rows.filter(r=>r.group==='main').map(r=>{
 const k=r.model.split('_')[0],n=k==='sota'?'CRM':k==='bgpeel'?'BG':k.toUpperCase(), a=x(r.repaired),b=y(r.damaged);
 return '<circle cx="'+a+'" cy="'+b+'" r="5" fill="'+(+r.clean>=98?'#007568':'#d2803f')+'"><title>'+r.model+' 修好 '+f(r.repaired)+' 误改 '+f(r.damaged)+'</title></circle>'+(['CRM','P6','Q1','Q4','PHYSAERO','V3','V4'].includes(n)?'<text x="'+(a+6)+'" y="'+(b-6)+'">'+n+'</text>':'')
}).join(''));
function line(idx){plot('chart',60,idx===1?70:85,idx===1?90:100,10,5,'训练轮次',idx===1?'纠错 %':'保持 %',(x,y)=>Object.entries(curves).map(([k,pts],i)=>{let c={crm:'#007568',cascadepsp:'#c35b28',overlock:'#7188b1'}[k];return '<polyline stroke-width="2" stroke="'+c+'" fill="none" points="'+pts.map(t=>[x(t[0]),y(t[idx])].join(',')).join(' ')+'"/><text x="'+(85+153*i)+'" y="303" fill="'+c+'">'+k+'</text>'}).join(''))}
$('lines').innerHTML='<button onclick="line(1)">纠错</button><button onclick="line(2)">保持</button>';line(1);
function select(i){let c=cases[i];$('info').innerHTML='<code>'+c.src+'</code><p>输入 '+f(c.ini*100)+'%　Q4 '+f(c.q4*100)+'%　CRM '+f(c.crm*100)+'%　CRM 修好 '+c.fixed+'，误改 '+c.bad+' 像素</p>'; $('large').href=$('qpic').src=c.panel;
 let ctx=$('cv').getContext('2d'),img=ctx.createImageData(1024,1024),m=atob(c.mask),colors=[[16,29,46],[228,84,65],[87,132,226],[28,180,154]];
 for(let j=0;j<1048576;j++){let t=(m.charCodeAt(j>>2)>>(6-2*(j%4)))&3;img.data.set(colors[t],4*j);img.data[4*j+3]=255}ctx.putImageData(img,0,0);[...$('buttons').children].forEach((b,j)=>b.className=i===j?'sel':'')}
$('buttons').innerHTML=cases.map((c,i)=>'<button onclick="select('+i+')">'+['漏栋','原始正确','偏移'][i]+' · '+c.id+'</button>').join('');select(0)
</script></html>"""
body=body.replace('ROWS',json.dumps(picks,ensure_ascii=False)).replace('CURVES',json.dumps(curves)).replace('CASES',json.dumps(cases))
(D/'index.html').write_text(body)
print(len(picks),len(cases),len(curves))
