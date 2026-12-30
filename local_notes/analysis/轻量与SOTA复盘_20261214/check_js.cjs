const fs=require('fs'),assert=require('assert')
const src=fs.readFileSync(__dirname+'/index.html','utf8').split('<script>')[1].split('</script>')[0]
const elements={};const ctx={createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData:()=>{}}
global.document={getElementById:id=>elements[id]??={value:'main',checked:false,children:[],getContext:()=>ctx}}
global.check=(rows,cases)=>{for(let a of [...rows.map(x=>x.report),...cases.map(x=>x.panel)])assert(fs.existsSync(__dirname+'/'+a));console.log('source links OK')}
new Function(src+';check(rows,cases);for(let k of Object.keys(cols)){order(k)};select(1);select(2);line(2);')()
for(let opt of ['main','three','all','other']){elements.filter.value=opt;elements.filter.onchange(); console.log(opt,elements.count.innerText)}
