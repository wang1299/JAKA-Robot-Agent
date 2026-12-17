"""Build a self-contained 3DGS preview using outputs from preview.py, no server needed."""
from pathlib import Path
import base64
import json
import sys

def build(root):
    data=json.loads((root/'views.json').read_bytes())
    images=root.parent/'indoor-76'/'images'
    originals={}
    for v in data['views']:
        if v['name'].startswith('cam'):
            i=int(v['name'][3:])
            src=images/f'{i:06d}.jpg'
            if src.is_file():
                originals[str(i)]='data:image/jpeg;base64,'+base64.b64encode(src.read_bytes()).decode('ascii')
        v['image']='data:image/jpeg;base64,'+base64.b64encode((root/(v['name']+'.jpg')).read_bytes()).decode('ascii')
    data['originals']=originals
    raw=(root/'room.splat').read_bytes()
    assert len(raw)==32*data['subset']
    page=Path(__file__).with_name("viewer.html").read_text(encoding='utf8')
    page=page.replace('/*VIEW_LIST*/null',json.dumps(data,separators=(',',':')))
    page=page.replace('SPLAT_BASE64',base64.b64encode(raw).decode('ascii'))
    (root/'JAKA-76.html').write_text(page,encoding='utf8')

if __name__=='__main__':
    build(Path(sys.argv[1]))
