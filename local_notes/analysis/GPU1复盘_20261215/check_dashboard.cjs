const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const page=fs.readFileSync(__dirname+'/index.html','utf8');
const els={},newEl=()=>({setAttribute(){},value:14});
const tabs=['BONAI','WHU','Inria'].map(textContent=>({...newEl(),textContent}));
const document={getElementById:id=>els[id]??=newEl(),querySelectorAll:()=>tabs};
vm.runInNewContext(page.split('<script>')[1].split('</script>')[0],{document});
assert(els.ranking.innerHTML.includes('84.29')&&els.ranking.innerHTML.includes('84.76'));
assert(els.diff.innerHTML.includes('-6.16')&&els.diff.innerHTML.includes('-5.09'));
assert(els.out.textContent.includes('83.83'));
tabs[1].onclick();assert(els.ranking.innerHTML.includes('91.74')&&!els.ranking.innerHTML.includes('CascadePSP'));
tabs[2].onclick();assert(els.ranking.innerHTML.includes('88.04'));
els.base.value='CascadePSP';els.base.onchange();assert(els.diff.innerHTML.includes('-0.48'));
els.clean.onclick();assert(els.out.textContent.includes('98.48'));
els.ep.value=1;els.ep.oninput();assert(els.out.textContent.includes('97.16'));
assert(!els.plot.innerHTML.includes('NaN'));console.log('dashboard interaction tests passed')
