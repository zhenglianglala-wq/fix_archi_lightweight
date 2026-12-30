"""Archive primary-source literature only; downloaded code is read as text, never run."""
from pathlib import Path
import urllib.request,urllib.parse,json,hashlib,concurrent.futures
from html.parser import HTMLParser
OUT=Path(__file__).resolve().parent/'literature';OUT.mkdir(exist_ok=True)
sources={
 'ans.pdf':'https://mosquito-risk.github.io/align-and-segment/static/pdfs/paper.pdf',
 'ans_page.html':'https://mosquito-risk.github.io/align-and-segment/',
 'omaf.pdf':'https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Revisiting_the_Necessity_of_Full_Accuracy_Weakly_Supervised_Object-Level_Offset_CVPR_2026_paper.pdf',
 'omaf_readme.txt':'https://raw.githubusercontent.com/dayunyan/OMAF-Building-Alignment/630bf76cf274bd6340a45f40bbafec3f43e8c2fb/README.md',
 'omaf_config.txt':'https://raw.githubusercontent.com/dayunyan/OMAF-Building-Alignment/630bf76cf274bd6340a45f40bbafec3f43e8c2fb/config/teq/instance_offset.py',
 'omaf_network.txt':'https://raw.githubusercontent.com/dayunyan/OMAF-Building-Alignment/630bf76cf274bd6340a45f40bbafec3f43e8c2fb/geoseg/models/InstanceOffsetNet.py',
 'maprepair.html':'https://arxiv.org/html/2007.12470',
 'segrefiner.html':'https://arxiv.org/html/2312.12425',
 'cascadepsp.html':'https://arxiv.org/html/2005.02551',
 'focalclick.html':'https://arxiv.org/html/2204.02574',
 'samrefiner.html':'https://arxiv.org/html/2502.06756',
 'promptmoe.html':'https://openaccess.thecvf.com/content/CVPR2026/html/Price_PromptMoE_A_Segmentation_Refinement_Framework_Leveraging_Mixture_of_Experts_for_CVPR_2026_paper.html',
 'promptmoe.pdf':'https://openaccess.thecvf.com/content/CVPR2026/papers/Price_PromptMoE_A_Segmentation_Refinement_Framework_Leveraging_Mixture_of_Experts_for_CVPR_2026_paper.pdf',
 'spatialcorrection.pdf':'https://openreview.net/pdf?id=Qc_OopMEBnC',
 'rural_correction.html':'https://arxiv.org/html/1901.08190',
 'crossref_rural.json':'https://api.crossref.org/works?rows=2&query.title='+urllib.parse.quote('Correcting rural building annotations in OpenStreetMap using convolutional neural networks'),
 'crossref_maprepair.json':'https://api.crossref.org/works?rows=2&query.title='+urllib.parse.quote('Map-Repair: Deep Cadastre Maps Alignment and Temporal Inconsistencies Fix in Satellite Images')}
class Extract(HTMLParser):
    def __init__(self):super().__init__();self.parts=[]
    def handle_data(self,d):self.parts.append(d)
def fetch(item):
    name,url=item
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'ArchitectureResearch/1.0 (primary-source literature verification)'})
        with urllib.request.urlopen(req,timeout=45) as r: data=r.read();resolved=r.url
        (OUT/name).write_bytes(data)
        if name.endswith('.html'):
            p=Extract();p.feed(data.decode('utf-8',errors='replace'));(OUT/(name+'.txt')).write_text('\n'.join(p.parts))
        return {'file':name,'url':url,'resolved_url':resolved,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'status':'ok'}
    except Exception as e:return {'file':name,'url':url,'status':'failed','error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:results=list(pool.map(fetch,sources.items()))
(OUT/'downloads.json').write_text(json.dumps({'retrieved':'2026-10-26','sources':results},ensure_ascii=False,indent=2)+'\n')
for r in results:print(r['file'],r['status'],r.get('error',r.get('bytes')))
