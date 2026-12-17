"""Export the workbench's read-only view using only local archived media."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re


def export(directory, cloud_data, archive):
    source=Path(__file__).resolve().parents[1]/"frontend"/"mapping"
    def asset(path):
        return (source/path).read_text(encoding="utf-8")
    html=asset("mapping.html")
    section=html[html.index('  <section id="indoor"'):html.index('  <footer>')].replace('aria-label="拟物体地图" hidden','aria-label="拟物体地图"')
    section=section.replace('<i data-icon="pin"></i>', '⌖').replace('<i data-icon="cube"></i>', '◇').replace('<i data-icon="expand"></i>', '⛶')
    index=json.loads((cloud_data/"indoor-index.json").read_bytes())
    index.pop("hall",None)
    if index["recent"]["title"]!=archive.name:
        raise ValueError("Incorrect historical point cloud")
    index["recent"]["plan"].pop("cells",None)
    rows=[json.loads(l) for l in (archive/"received_frames/metadata.jsonl").read_text().splitlines()]
    scenes=json.loads((directory/"scene.json").read_bytes())
    session=scenes["sessions"][1]
    recent=index["recent"]
    if (session.get("batch_id")!=archive.name or session.get("coordinate")!=recent["model"]["coordinate"]
            or len(rows)!=session["frames"] or len(rows)!=recent["frames"]):
        raise ValueError("The 3D archive must match the map's exact indoor source")
    pictures=[]
    for i,row in enumerate(rows):
        name=Path(row["rgb_path"]).name
        if i!=row["frame_id"] or not re.fullmatch(r"\d+\.\d+\.jpg",name):
            raise ValueError("Invalid frame mapping")
        if (scenes["pictures"][scenes["sessions"][0]["frames"]+i]!=name or
                (directory/"rgb"/name).read_bytes()!=(archive/"received_frames"/"rgb"/name).read_bytes()):
            raise ValueError("Differing 2D and 3D evidence sources")
        pictures.append(name)
    data=json.dumps(dict(scene=scenes,index=index,cloudPictures=pictures), ensure_ascii=False, allow_nan=False).replace("<","\\u003c")
    cloud_file=directory/"cloud.bin" if scenes.get("model") else cloud_data/"indoor-cloud.bin"
    raw=cloud_file.read_bytes()
    model=scenes.get("model")
    if model and (model["coordinate"]!=scenes["coordinate"] or len(raw)!=model["vertices"]*9
                  or hashlib.sha256(raw).hexdigest()!=model["sha256"]):
        raise ValueError("Point cloud and scene do not match")
    cloud=base64.b64encode(raw).decode("ascii")
    doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>室外与室内 · 拟物体地图</title>
<style>""" + asset("mapping.css") + """
:root{--head:52px}body{grid-template-rows:var(--head) minmax(0,1fr)}
header{display:flex;align-items:center;gap:15px;padding:0 18px;border-bottom:1px solid #dce5e8}
header strong{color:#007c71;font-size:21px}
header small{color:#476277;margin-left:auto}
</style></head><body data-mode="indoor"><header><strong>JAKA</strong><b>拟物体地图</b>
<small>三层 · 离线查看</small></header><main>""" + section + """</main>
<button id="boxfusion-view" hidden></button>
<script>
const $=id=>document.getElementById(id);
const archive="""+data+""";
function decodeCloud(data){
  const str=atob(data),out=new Uint8Array(str.length);
  for(let i=0;i<str.length;i++)out[i]=str.charCodeAt(i);
  return out.buffer;
}
window.mappingArchive={
  read(url){
    if(url.endsWith("/cloud"))return {arrayBuffer:()=>decodeCloud('"""+cloud+"""')};
    if(url.endsWith("/index"))return {json:()=>archive.index};
    if(url.endsWith("/scene"))return {json:()=>archive.scene};
    if(url.endsWith("/list"))return {json:()=>[{id:"combined",title:archive.scene.title}]};
    throw Error("没有该存档");
  },
  photo(view,frame){return "rgb/"+(view==="three"&&!archive.scene.model?archive.cloudPictures:archive.scene.pictures)[frame]}
};
</script><script>""" + asset("mapping-indoor.js") + """
window.dispatchEvent(new CustomEvent("workspace-change",{detail:"indoor"}));
</script></body></html>"""
    (directory/"index.html").write_text(doc,encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ["directory","cloud_data","archive"]:
        parser.add_argument(key, type=Path)
    export(**vars(parser.parse_args()))
