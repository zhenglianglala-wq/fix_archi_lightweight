from pathlib import Path
import csv,json
a=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader(open(a/n,encoding='utf-8-sig')))
scores=[r for r in read('audit.csv') if r['rule'] in ('gated','calibrated')]
curve=read('x1_x3_validation.csv')
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GPU1 · 屋顶纠错实测</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f4;color:#183241;font:15px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}main{max-width:1100px;padding:4vw 3vw;margin:auto}h1{font-size:clamp(24px,4vw,37px);line-height:1.25;margin:8px 0}h2{margin:0 0 8px;font-size:20px}.meta{letter-spacing:1px;color:#126758;font-weight:600}section{margin:20px 0;background:white;border:1px solid #dde4e4;border-radius:14px;padding:22px}button,select{font:inherit;background:white;border:1px solid #ccd6d6;padding:5px 14px;border-radius:7px;color:#183241;cursor:pointer}button[aria-pressed=true]{background:#18514a;color:white}p,small{color:#536875}p{margin:7px 0}div.scroll{overflow:auto}table{white-space:nowrap;width:100%;border-collapse:collapse}th,td{text-align:right;padding:9px;border-bottom:1px solid #e8eeee}td:first-child,th:first-child{text-align:left}th{color:#546b79;font-size:13px}.focus{background:#e2f5ee;font-weight:650}#diff td{font-weight:600}.good{color:#0a6654}.bad{color:#af442c}#plot{min-width:540px;display:block;width:100%}input{width:100%;accent-color:#087960}a{color:#095f64}.tools{display:flex;flex-wrap:wrap;gap:6px;margin:12px 0;align-items:center}.tools span{margin-left:auto}small{font-size:13px}</style>
<main><div class="meta">GPU 1　/　2026.12.15　/　16:53 快照</div><h1>屋顶纠错　X1 距 CascadePSP 还差 0.48 个百分点</h1>
<p>BONAI 原生审核 · X1 三库纠错均值 88.02%，最低保持 99.35%。X 系列沿用 Inria 512 训练图，SOTA 队列仅训练 BONAI 裁片。下表用于诊断，训练条件不同。</p>
<section><h2>01　同库审核</h2><div class="tools" id="sets"><button>BONAI</button><button>WHU</button><button>Inria</button><span id="start"></span></div>
<div class="scroll"><table><thead><tr><th>模型</th><th>参数 M</th><th>纠错 %</th><th>保持 %</th><th>边界 F1 %</th><th>偏移</th><th>缺损</th><th>漏栋</th><th>混合</th><th>净修好 万像素</th></tr></thead><tbody id="ranking"></tbody></table></div>
<small>仅展示该库有结果的模型。保持低于 98% 标红。参数超过 20M 的模型仅作参考。采用各报告既定阈值，四类错标等权。</small></section>
<section><h2>02　X1 的变化来自哪里</h2><div class="tools"><label for="base">对照模型</label><select id="base"></select><span>差值单位为百分点</span></div>
<div class="scroll"><table><thead><tr><th>数据集</th><th>纠错</th><th>保持</th><th>边界 F1</th><th>偏移</th><th>缺损</th><th>漏栋</th><th>混合</th></tr></thead><tbody id="diff"></tbody></table></div>
<p>相对 R6，X1 在 BONAI 缺损类领先 7.16 点，在 WHU 和 Inria 漏栋类分别落后 6.16 和 5.09 点。</p></section>
<section><h2>03　X1 与 X3 同轮快速验证</h2><div class="tools"><button id="iou">纠错 IoU</button><button id="clean">正确输入保持</button><span><b style="color:#226e9b">● X1</b>　<b style="color:#b14b21">● X3</b></span></div>
<div class="scroll"><svg id="plot" viewBox="0 0 900 218" role="img" aria-label="X1 和 X3 的前 14 轮 BONAI 验证曲线"></svg></div><input aria-label="选择轮次" id="ep" type="range" min="1" max="14" value="14"><b id="out"></b>
<p>固定抽取 BONAI 校准集 96 图，每图五种输入。X3 的最终审核尚未完成。滑动查看相同轮次，勿将验证曲线与上表直接排序。</p></section>
<a href="复盘.md">分析报告</a>　<a href="audit.csv">全量审核表</a>　<a href="modes.csv">分模式计数</a>　<a href="sources.csv">来源与哈希</a></main>
<script>
const scores=__SCORES__,curve=__CURVE__,el=id=>document.getElementById(id),keys=['final','clean','bf1','shift','partial','missing','mixed'],pct=n=>(100*n).toFixed(2),fmt=v=>(v>0?'+':'')+v.toFixed(2),sets=['BONAI','WHU','Inria'];
function rank(ds){
 document.querySelectorAll('#sets button').forEach(b=>b.setAttribute('aria-pressed',b.textContent===ds));
 const z=scores.filter(r=>r.dataset===ds).sort((a,b)=>b.final-a.final);
 el('start').textContent='原始输入 '+pct(z[0].input)+'%';
 el('ranking').innerHTML=z.map(r=>'<tr class="'+(r.model==='X1'?'focus':'')+'"><td>'+r.model+'</td><td>'+(r.params/1e6).toFixed(2)+'</td>'+keys.map(k=>'<td class="'+(k==='clean'&&+r[k]<.98?'bad':'')+'">'+pct(r[k])+'</td>').join('')+'<td>'+(r.net/1e4).toFixed(1)+'</td></tr>').join('')
}
document.querySelectorAll('#sets button').forEach(b=>b.onclick=()=>rank(b.textContent));rank('BONAI');
el('base').innerHTML=[...new Set(scores.map(r=>r.model))].filter(n=>n!=='X1').map(n=>'<option>'+n+'</option>').join('');el('base').value='R6';
function diff(){el('diff').innerHTML=sets.map(ds=>{let get=n=>scores.find(r=>r.model===n&&r.dataset===ds),x=get('X1'),b=get(el('base').value);if(!b)return '';return '<tr><td>'+ds+'</td>'+keys.map(k=>{let d=(x[k]-b[k])*100;return '<td class="'+(d>0?'good':'bad')+'">'+fmt(d)+'</td>'}).join('')+'</tr>'}).join('')}
el('base').onchange=diff;diff();
let key='iou';function draw(){
 for(let k of ['iou','clean'])el(k).setAttribute('aria-pressed',key===k);
 const idx=+el('ep').value-1,t=curve[idx],lo=key==='iou'?76:95,hi=key==='iou'?86:100,x=i=>60+i*62,y=n=>184-160*(n-lo)/(hi-lo);
 let s='';for(let i=0;i<=5;i++){let v=lo+i*(hi-lo)/5;s+='<path stroke="#dae4e6" d="M60 '+y(v)+'H866"/><text x="12" y="'+(y(v)+5)+'">'+v+'%</text>'}
 s+='<path stroke="#6f8691" stroke-dasharray="4 3" d="M'+x(idx)+' 15V184"/>';
 curve.forEach((r,i)=>s+='<text text-anchor="middle" x="'+x(i)+'" y="207">'+r.epoch+'</text>');
 for(let [n,color] of [['x1','#226e9b'],['x3','#b14b21']]){let k=n+'_'+key;s+='<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+curve.map((r,i)=>x(i)+','+y(100*r[k])).join(' ')+'"/><circle cx="'+x(idx)+'" cy="'+y(100*t[k])+'" r="5" fill="'+color+'"/>'}
 el('plot').innerHTML=s;el('out').textContent='第 '+t.epoch+' 轮　X1 '+pct(t['x1_'+key])+'%　X3 '+pct(t['x3_'+key])+'%　X3 相差 '+fmt(100*(t['x3_'+key]-t['x1_'+key]))+' 个百分点'}
el('ep').oninput=draw;for(let k of ['iou','clean'])el(k).onclick=()=>{key=k;draw()};draw();
</script></html>"""
(a/'index.html').write_text(page.replace('__SCORES__',json.dumps(scores)).replace('__CURVE__',json.dumps(curve)))
