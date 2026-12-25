// Read-only scene transitions. Exercise the actual client without a robot.
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const vm = require("node:vm");
const B="20260102-101010-aaaaab", prefix="/api/mapping/life/draft/"+B;
const elements=new Map(),events={},requests=[],images=[];
function el(){
  return {children:[],value:"",dataset:{},hidden:false,style:{},textContent:"",
    append(...items){this.children.push(...items)},addEventListener(){},
    replaceChildren(...items){this.children=items;this.value=items[0]?.value||""},
    close(){},showModal(){},scrollIntoView(){},setAttribute(k,v){this[k]=v},
    getContext(){return {drawImage(){},strokeRect(){},scale(){},rotate(){},translate(){},
      getImageData(){return {data:new Uint8Array(4)}},putImageData(){}}}};
}
function $(id){if(!elements.has(id))elements.set(id,el());return elements.get(id)}
const draft={draft:B,title:B,finished:true,walk:true,run:3,frames:471,coordinate:"scan",plan:{resolution:.05,origin_x:1,origin_y:0},
  objects:[{id:"#3",name:"杯子",xyz:[2,3,1],evidence:[{frame:3,box:[0,0,3,3],date:"a"}]}],
  sessions:[{batch_id:B,captures:[{frame:0,date:"b",xy:[.1,.2]}]}],
  model:{tileVersion:"correct",coordinate:"scan",vertices:2,tiles:[{index:0,vertices:2}]}};
const published={...draft,version:"V1.0",draft:undefined,frames:289,sessions:[{frames:289}]};
const env={$,console,AbortController,Response,setTimeout,clearTimeout,
  Image:class {async decode(){images.push(this.src)}},
  Option:class {constructor(text,value){Object.assign(this,{text,value})}},
  history:{replaceState(_,__,h){env.location.hash=h}},location:{hash:"",hostname:"localhost"},
  requestAnimationFrame:()=>1,ResizeObserver:class{observe(){}},
  document:{createElement:el,querySelectorAll:()=>[]},window:{addEventListener(k,fn){events[k]=fn}},
  fetch:async(url,opt)=>{
    assert.ok(!opt.method);requests.push(url);
    if(url.endsWith("products/list"))return Response.json([{id:"combined",tour:true}]);
    if(url.endsWith("life/status"))return Response.json({current:"V1.0",versions:[{version:"V1.0"}],
      scans:[{batch:B,frames:471,can_preview:true,sealed:true}]});
    if(url===prefix+"/scene")return Response.json(draft);
    if(url===prefix+"/tile/correct/0")return new Response(new Uint8Array(18));
    if(url.endsWith("/alignment"))return Response.json({base:"V1.0",fit:{qualified:true,
      transform:[[1,0,0,1],[0,1,0,2]]}});
    if(url.endsWith("scene"))return Response.json(published);
    throw Error("unexpected resource "+url);
  }};
const src=fs.readFileSync(path.join(__dirname,"../frontend/mapping/mapping-indoor.js"),"utf8");
vm.runInNewContext(src.replace(/\}\)\(\);\s*$/, "window.load=load; window.count=()=>cloud?.n;})();"),env);
(async()=>{
  await env.window.load("map");
  const sel=$("atlas-source");
  assert.equal(sel.children.length,2);
  assert.match(sel.children[1].text,/01-02 18:10/);
  sel.value="draft/"+B;
  await sel.onchange();
  assert.match($("room-count").textContent,/471/);
  assert.ok($("rescan-tools").hidden);
  assert.ok(images.includes(prefix+"/rgb/3.jpg"));
  assert.ok($("room-tour").href.endsWith(B+"/walk"));
  $("room-browse").onclick();
  assert.equal($("capture-depth").src,prefix+"/depth_preview/0.jpg");
  await $("atlas-overlay").onclick();
  assert.equal($("atlas-overlay")["aria-pressed"],"true");
  await env.window.load("three");
  assert.equal(env.window.count(),2);
  assert.equal(sel.value,"draft/"+B);
  assert.ok(requests.includes(prefix+"/tile/correct/0"));
  assert.ok(!requests.some(url=>url.endsWith("combined/cloud")));
  await env.window.load("map");
  sel.value="";await sel.onchange();
  assert.match($("room-count").textContent,/289/);
  assert.ok(!$("rescan-tools").hidden);
  assert.equal($("room-tour").href,"/mapping-tour");
  assert.ok($("atlas-overlay").hidden);
  assert.equal(env.location.hash,"#objects");
  console.log("OK: published -> standalone -> overlay -> full cloud -> published");
})().catch(e=>{console.error(e);process.exitCode=1});
