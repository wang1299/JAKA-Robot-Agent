"use strict";

// Historical coordinates belong to their own scene. No navigation or chassis API is used here.
(() => {
  const root = "/api/mapping/indoor/", canvas = $("room-map"), ctx = canvas.getContext("2d");
  const cloudCanvas = document.createElement("canvas");
  const cloudCtx = cloudCanvas.getContext("2d");
  let index, scene, picture, cloud, picked, gesture, selectedExample = "";
  let page = 0, epoch = 0, imageEpoch = 0, pending = 0, hits = [], rows = [];
  let view = "map", zoom = 1, offset = [0,0], yaw = 0, tilt = .92, baseScale = 1, center = [];
  const open = () => !$("indoor").hidden;
  const message = text => { $("room-message").textContent = text; };
  const url = path => root + index.revision + "/" + path;
  function button(label, action) {
    const el = document.createElement("button");
    el.textContent = label;
    el.onclick = action;
    return el;
  }
  function schedule() {
    if (pending || !open()) return;
    pending = requestAnimationFrame(() => { pending = 0; draw(); });
  }
  // Render the previous map in the scan's frame. The inverse SE(2) is for
  // display only. Never assign permanent IDs or infer a deletion on this view.
  async function compareScan() {
    if(!draft || !scene)return;
    const toggle=$("atlas-overlay"), seq=++overlayRequest;
    if(overlay){
      $("room-source").textContent=overlay.original;
      overlay=null;toggle.setAttribute("aria-pressed","false");schedule();return;
    }
    toggle.disabled=true;
    const label=$("room-source"),original=label.textContent;
    label.textContent="正在核对新旧地图的墙线…";
    try {
      const {fit,base}=await (await get(life+"batch/"+draft+"/alignment")).json();
      if(seq!==overlayRequest)return;
      if(!fit.qualified)throw Error("配准证据不足，需在“配准与发布”中核对地标");
      const path=life+base+"/";
      const prior=await (await get(path+"scene")).json();
      if(seq!==overlayRequest)return;
      const t=fit.transform, a=t[0][0],b=t[1][0];
      const inverse=([x,y,z])=>[a*(x-t[0][3])+b*(y-t[1][3]),-b*(x-t[0][3])+a*(y-t[1][3]),z??.12];
      // Clip old markers to the same bounds as the cropped wall layer. Otherwise
      // the corridor appears as isolated rings floating outside an indoor scan.
      const g=scene.plan, points=prior.objects.filter(o=>o.xyz).map(o=>inverse(o.xyz))
        .filter(([x,y])=>!g.width || !g.height || (
          x>=g.origin_x && x<g.origin_x+g.width*g.resolution &&
          y>=g.origin_y && y<g.origin_y+g.height*g.resolution));
      let walls;
      if(view==="map"){
        const im=new Image();im.src=path+"raw.png";await im.decode();
        if(seq!==overlayRequest)return;
        // Crop before reading pixels: only keep the viewport of this scan.
        walls=document.createElement("canvas");
        walls.width=picture.width*3;walls.height=picture.height*3;
        const pen=walls.getContext("2d"),r=3/g.resolution,m=prior.plan;
        pen.imageSmoothingEnabled=false;
        pen.translate(-g.origin_x*r,walls.height+g.origin_y*r);
        pen.scale(r,-r);
        pen.rotate(-Math.atan2(b,a));
        pen.translate(m.origin_x-t[0][3],m.origin_y-t[1][3]+im.height*m.resolution);
        pen.scale(m.resolution,-m.resolution);
        pen.drawImage(im,0,0);
        const pixels=pen.getImageData(0,0,walls.width,walls.height), v=pixels.data;
        for(let i=0;i<v.length;i+=4){
          if(!v[i+3]||v[i]>=60){v[i+3]=0;continue}
          v[i]=137;v[i+1]=66;v[i+2]=215;v[i+3]=196;
        }
        pen.putImageData(pixels,0,0);
      }
      overlay={original,walls,points};
      toggle.setAttribute("aria-pressed","true");
      label.textContent="紫色"+(walls?"墙线和":"")+"空心圈为 "+base+" · 本批为实心点 · 仅供核对";
      schedule();
    }catch(e){
      if(seq===overlayRequest)label.textContent=e.message||"对比加载失败";
    }finally{if(seq===overlayRequest)toggle.disabled=false}
  }
  if($("atlas-overlay"))$("atlas-overlay").onclick=compareScan;
  function fit() {
    zoom = 1;
    offset = [0,0];
    yaw = view==="three" && scene?.model?.unit_m ? -1.04 : 0;
    tilt = 1.05;
    schedule();
  }
  const products = "/api/mapping/products/";
  const offline = window.mappingArchive;
  let requestedBatch = "", source = "", scope = "", finish = true;
  let loading, pinned="", comparison="", assets="", locateUid="";
  const life="/api/mapping/life/", chooser=$("atlas-source");
  let draft="", overlay=null, overlayRequest=0;
  function versionMenu(info) {
    if(!chooser)return;
    const drafts=info.scans.filter(s=>s.can_preview && s.sealed);
    const options=[new Option("正式地图 · "+info.current,"")];
    for (const s of drafts) {
      // Batch IDs are UTC. Show the same UTC+8 clock as the evidence photos.
      const id=s.batch;
      const stamp=Date.UTC(+id.slice(0,4),+id.slice(4,6)-1,+id.slice(6,8),+id.slice(9,11)+8,+id.slice(11,13));
      const date=Number.isFinite(stamp)?new Date(stamp).toISOString().slice(5,16).replace("T"," "):id;
      const title=(s.included?"已收录批次":s===drafts[0]?"最新预览":"批次预览")+" · "+date+" · "+s.frames+" 帧";
      const item=new Option(title,"draft/"+s.batch);item.title=s.batch;options.push(item);
    }
    for(const v of info.versions) if(v.version!==info.current || pinned===v.version)
      options.push(new Option((v.version===info.current?"固定版本":"历史地图")+" · "+v.version,v.version));
    const key=draft?"draft/"+draft:pinned;
    if(key&&!options.some(o=>o.value===key))options.push(new Option("批次未就绪 · 请刷新",key));
    chooser.hidden=false;
    chooser.replaceChildren(...options);
    chooser.value=key;
    chooser.dataset.draft=String(!!draft);
    chooser.title=draft?"独立预览 · "+draft:"选择正式版本或建图批次";
  }
  function switchScene(detail) {
    if(!open() && (!$("drive-end").hidden || ($("drive-profile").disabled && !$("drive-start").hidden))) {
      if(typeof toast==="function")toast("请先结束控制，再切换地图");
      return;
    }
    locateUid=detail.uid||"";
    scope="";selectedExample="";scan=null;
    $("room-query").value="";
    draft=detail.draft||"";pinned=detail.version||"";comparison=detail.compare||"";
    requestedBatch="combined";scene=null;
    view=detail.view||"map";
    if(!open())desk.setMode("indoor");
    else return load(view,true);
  }
  if(chooser)chooser.onchange=()=>{
    const key=chooser.value;
    return switchScene(key.startsWith("draft/")?{draft:key.slice(6),view}:{version:key,view});
  };
  if($("atlas-align"))$("atlas-align").onclick=()=>{
    if(draft)window.dispatchEvent(new CustomEvent("inspect-registration",{detail:draft}));
  };
  const tileCache=new Map();
  function cacheTile(key,data) {
    tileCache.delete(key);
    tileCache.set(key,data);
    while (tileCache.size>350) tileCache.delete(tileCache.keys().next().value);
  }
  async function tiled(model, signal) {
    const entries=Object.values(model.tiles);
    const n=model.vertices;
    const bytes=new ArrayBuffer(n*9), pos=new Int16Array(bytes,0,3*n), col=new Uint8Array(bytes,6*n);
    let cursor=0,index=0,completed=0;
    async function worker() {
      while(index<entries.length) {
        const tile=entries[index++],count=tile.vertices;
        const local=tile.index!=null;
        const key=local?model.tileVersion+"/"+tile.index:tile.sha256;
        let data=tileCache.get(key);
        if(!data) {
          data=await downloadCloud((local?assets+"/tile/":life+"tile/")+key,tile,signal,true);
          if (signal.aborted) return;
          cacheTile(key,data);
        }
        if (signal.aborted) return;
        pos.set(new Int16Array(data,0,count*3),cursor);
        col.set(new Uint8Array(data,count*6),cursor);
        cursor+=count*3;
        message("正在合并点云分块 · "+Math.floor(++completed*100/entries.length)+"%");
      }
    }
    await Promise.all(Array.from({length:4},worker));
    if(signal.aborted)throw signal.reason;
    if(cursor!==n*3)throw Error("点云分块不完整");
    return bytes;
  }
  function splitBase(bytes,model) {
    const p=new Int16Array(bytes,0,model.vertices*3),c=new Uint8Array(bytes,model.vertices*6),parts=new Map();
    for (const [key,t] of Object.entries(model.tiles)) {
      const b=new ArrayBuffer(t.vertices*9);
      parts.set(key,{b,p:new Int16Array(b,0,t.vertices*3),c:new Uint8Array(b,t.vertices*6),i:0});
    }
    for(let j=0;j<p.length;j+=3) {
      const x=Math.floor((p[j]*model.unit_m+model.origin[0])/3), y=Math.floor((p[j+1]*model.unit_m+model.origin[1])/3);
      const part=parts.get(x+"_"+y);
      if(!part || part.i>=part.p.length) return;
      for(let k=0;k<3;k++){part.p[part.i]=p[j+k];part.c[part.i++]=c[j+k]}
    }
    for(const [key,part] of parts) if(part.i===part.p.length) cacheTile(model.tiles[key].sha256,part.b);
  }
  async function get(url) {
    if (offline) return offline.read(url);
    const r=await fetch(url,{cache:"no-store",signal:loading.signal});
    if (!r.ok) throw Error("未能读取地图数据，请刷新重试");
    return r;
  }
  async function downloadCloud(path, model, signal, quiet=false) {
    if (offline) return (await offline.read(path)).arrayBuffer();
    let bytes, received=0, tag=model?.sha256 ? '"'+model.sha256+'"' : "";
    const mismatch="点云版本与当前地图不一致，请点击刷新";
    for (let attempt=0; attempt<3; ++attempt) {
      if (signal.aborted) throw signal.reason;
      const headers={};
      if (tag) headers["If-Match"]=tag;
      if (received && tag) headers.Range="bytes="+received+"-";
      const controller=new AbortController();
      const cancel=()=>controller.abort();
      signal.addEventListener("abort",cancel,{once:true});
      let timer;
      const reset=()=>{
        clearTimeout(timer);
        timer=setTimeout(cancel,25000);
      };
      try {
        reset();
        const r=await fetch(path,{cache:"no-store",headers,signal:controller.signal});
        if (r.status===412 || r.status===416) throw Error(mismatch);
        if (!r.ok) throw Error("点云读取失败，请点击刷新");
        const etag=r.headers.get("ETag");
        if (tag && etag && tag!==etag) throw Error(mismatch);
        tag=etag || "";
        const length=Number(r.headers.get("Content-Length"));
        if (r.status===206) {
          if (!headers.Range || !etag || r.headers.get("Content-Range")!==
              "bytes "+received+"-"+(bytes.length-1)+"/"+bytes.length) throw Error(mismatch);
        } else {
          received=0;
          const size=model ? model.vertices*9 : length;
          if (!Number.isSafeInteger(size) || size<=0 || size%9 || (length && length!==size)) throw Error(mismatch);
          bytes=new Uint8Array(size);
        }
        const reader=r.body.getReader();
        let shown=-1;
        while (received<bytes.length) {
          reset();
          const {done,value}=await reader.read();
          if (done) throw new TypeError("incomplete");
          if (signal.aborted) throw signal.reason;
          if (received+value.length>bytes.length) throw Error(mismatch);
          bytes.set(value,received);
          received+=value.length;
          const percent=Math.floor(received*100/bytes.length);
          if (!quiet && percent!==shown) {
            message((attempt?"正在续传三维点云":"正在加载三维点云")+" · "+percent+"%");
            shown=percent;
          }
        }
        return bytes.buffer;
      } catch (error) {
        if (signal.aborted || !(error instanceof TypeError || error.name==="AbortError")) throw error;
        if (attempt===2) throw Error("点云下载中断，请检查网络后点击右上角刷新");
        message("点云传输中断，正在重试（"+(attempt+1)+"/2）");
        await new Promise(resolve=>setTimeout(resolve,500*(attempt+1)));
      } finally {
        clearTimeout(timer);
        signal.removeEventListener("abort",cancel);
        controller.abort();
      }
    }
  }
  async function load(name, refresh = false, preserve = false) {
    const request = ++epoch;
    loading?.abort();
    loading=new AbortController();
    overlay=null;++overlayRequest;
    if($("atlas-overlay")){
      $("atlas-overlay").hidden=$("atlas-align").hidden=true;
      $("atlas-overlay").setAttribute("aria-pressed","false");
      $("atlas-overlay").disabled=false;
    }
    if($("life-return"))$("life-return").hidden=true;
    if($("life-scene"))$("life-scene").textContent="版本与更新";
    const carry=selectedExample==="online" && scan && !requestedBatch;
    const oldPage=page;
    const oldView=view;
    preserve=preserve || carry;
    $("rescan-tools").hidden=true;
    const previous = preserve ? picked?.id : null;
    view = name;
    scene = picture = picked = gesture = null;
    hits = [];
    ++imageEpoch;
    $("room-evidence").hidden = true;
    if ($("room-tour")) $("room-tour").hidden = true;
    $("room-browse").hidden=true;
    $("capture-dialog").close();
    $("room-list").replaceChildren();
    $("room-examples").replaceChildren();
    $("room-description").hidden = true;
    if (!preserve) { selectedExample=""; scope=""; $("room-query").value=""; }
    for (const id of ["room-total","room-count","room-help","scene-id","room-source"]) $(id).textContent="";
    const three=name==="three";
    $("room-query").placeholder=three?"搜索名称或编号":"搜索物体，例如鼠标、杯子";
    $("room-batch").hidden=$("room-finish").hidden=three;
    $("cloud-options").hidden=!three;
    $("room-full").hidden=!three || !!offline;
    $("room-full").href="http://"+location.hostname+":18147/#recent";
    document.querySelectorAll("[data-scene]").forEach(b => b.setAttribute("aria-pressed", b.dataset.scene===name));
    message(three ? "正在加载三维点云…" : "正在读取地图…");
    schedule();
    try {
      let room, image;
      {
        const [choices,info] = await Promise.all([
          get(products+"list").then(r=>r.json()),
          !offline && chooser ? get(life+"status").then(r=>r.json()).catch(()=>null) : null
        ]);
        if(request!==epoch) return;
        if(info)versionMenu(info);
        if(draft && info && !info.scans.some(s=>s.batch===draft && s.can_preview && s.sealed))
          throw Error("本批拟物体尚未就绪，请刷新或切换至正式地图");
        const sel = $("room-batch");
        const value = requestedBatch || sel.value;
        requestedBatch="";
        sel.replaceChildren(...choices.map(c=>new Option(c.title,c.id)));
        if (choices.some(c=>c.id===value)) sel.value=value;
        source=draft?"draft":three ? (choices.some(c=>c.id==="combined")?"combined":"") : sel.value;
        if ($("room-tour")) $("room-tour").hidden = !!offline || source!=="combined" ||
          !choices.some(c=>c.id==="combined" && c.tour===true);
        sel.hidden=!!draft || !!pinned || three || choices.length<2;
        if($("atlas-align"))$("atlas-align").hidden=!draft || !info?.scans.some(s=>s.batch===draft && !s.included);
      }
      if (source) {
        const requested=source==="combined" && pinned;
        const path=draft?life+"draft/"+draft:requested?life+pinned+(comparison?"/compare/"+comparison:""):products+source;
        room=await (await get(path+"/scene")).json();
        if (request!==epoch) return;
        assets=room.version?life+room.version:path;
        if($("life-return")) $("life-return").hidden=!requested || !comparison;
        if($("room-tour")){
          $("room-tour").href=draft?life+"batch/"+draft+"/walk":"/mapping-tour";
          $("room-tour").textContent=draft?"本批漫游 ↗":"进入漫游 ↗";
          $("room-tour").title=draft?"打开本次扫描的三维漫游":"打开基线三维漫游";
          if(draft)$("room-tour").hidden=!room.walk;
        }
        if ($("life-scene") && room.version) {
          $("life-scene").textContent=comparison?room.version+" 对比 "+comparison:"版本与更新";
          if ($("room-tour") && room.version!=="V1.0") $("room-tour").textContent="基线漫游 ↗";
        }
        if(request!==epoch) return;
        if (draft && three && !room.model) throw Error("本批点云尚未就绪，可先查看二维地图");
        if (three && !room.model) source="";
      }
      if (!source) {
        if (!index || refresh) {
          const data = await (await get(root+"index")).json();
          if(request!==epoch) return;
          if(index?.revision!==data.revision) cloud=null;
          index=data;
        }
        room=three?index.recent:index.hall;
      }
      if (three) {
        const revision=source?(room.model.tileVersion||room.model.sha256):index.revision;
        if (source && room.model.coordinate!==room.coordinate) throw Error("点云数据与地图不符");
        if (refresh || cloud?.revision!==revision) cloud=null;
        $("room-full").hidden=!!offline || !!source;
      }
      if (!three) {
        if(draft && !room.finished)finish=false;
        $("room-finish").hidden=!source || (!!draft && !room.finished);
        $("room-finish").setAttribute("aria-pressed",String(finish));
        $("room-finish").textContent=finish?"已修整 · 看原图":"原图 · 自动修整";
        image=new Image();
        image.src=offline ? (finish?"finished.png":"map.png") : source ? assets+(finish?"/map.png":"/raw.png") : url("hall.png");
        await image.decode();
        if(request!==epoch) return;
        if(!source) image=desk.colourMap(image);
      }
      if(request!==epoch) return;
      scene=room;
      picture=image;
      if(!offline && open() && (draft || location.hash.startsWith("#preview="))){
        history.replaceState(history.state,"",draft?"#preview="+draft:"#objects");
      }
      if($("atlas-overlay"))$("atlas-overlay").hidden=!draft;
      $("scene-id").textContent=source==="combined"?"室外 + 室内":three&&!draft?"室内 · "+room.title:room.title;
      $("room-count").textContent=room.objects.length+" 个物体 · "+room.frames+(source||three?" 组 RGB-D":" 张照片");
      $("scene-id").title=room.sessions?.[1]?.batch_id || room.title;
      $("room-help").textContent=three?"拖动旋转 · 滚轮缩放":source==="combined"?"室外 "+totals(0)+" 组 · 室内 "+totals(1)+" 组":"拖动平移 · 滚轮缩放";
      $("room-source").textContent=three?(source?(room.model.vertices/10000).toFixed(1)+" 万点 · 拖动旋转 · Shift 拖动平移":"历史点云 · 仅查看"):!source?"走廊底图":finish?"修整展示图 · 灰色为未知区域":"原始 SLAM · 仅查看";
      if(draft){
        $("room-count").textContent=room.objects.length+" 条记录 · "+room.frames+" 组 RGB-D";
        $("room-help").textContent="批次坐标 · 处理版本 "+room.run;
        $("room-browse").hidden=false;
        $("room-source").textContent="独立预览 · "+(three?room.model.vertices.toLocaleString()+" 点 · Shift 拖动平移":(finish?"修整图":"原始图")+" · 仅本批数据");
      }
      if (!three || cloud) message("");
      if (!preserve || oldView!==view) fit();
      if (carry && !liveResults()) {selectedExample="";scope="";}
      filter(previous);
      if(locateUid){
        const target=scene.objects.find(o=>o.uid===locateUid);
        locateUid="";
        if(target){choose(target);centre(target,3)}
      }
      if (carry && liveResults() && rows.length) {
        if (oldView!==view) focusRows();
        if (picked?.id===previous && oldPage>0 && oldPage<picked.evidence.length) {page=oldPage;evidence();}
      }
      restoreScan();
      // The index and photos stay usable even while the point cloud is in transit.
      if (three && !cloud) {
        const revision=source?(room.model.tileVersion||room.model.sha256):index.revision;
        const bytes=room.model.tiles && room.version!=="V1.0" ? await tiled(room.model,loading.signal) :
            await downloadCloud(source?products+source+"/cloud":url("cloud"),
                                        source?room.model:null,loading.signal);
        if(request!==epoch) return;
        if(room.version==="V1.0" && room.model.tiles) splitBase(bytes,room.model);
        const n=bytes.byteLength/9;
        if(!Number.isInteger(n)||!n||source && n!==room.model.vertices) throw Error("点云数据与地图不符");
        cloud={revision,n,pos:new Int16Array(bytes,0,n*3),rgb:new Uint8Array(bytes,n*6)};
        $("room-locate").disabled=!picked?.xyz;
        message("");
        if ((scope || liveResults()) && rows.length) focusRows();
        else schedule();
      }
    } catch(e) {
      if (request===epoch) message(e instanceof TypeError?"地图读取失败，请检查网络后点击刷新":e.message||"地图读取失败，请刷新");
    }
  }
  const pct = value => Number.isFinite(value) ? (value*100).toFixed(1)+"%" : "—";
  const queryBox=$("room-query"), threshold=$("rescan-threshold");
  let scan=null;
  const canSearch=()=>!offline && !pinned && source==="combined" && !!scene?.sessions?.length;
  const totals=zone=>scene.sessions.reduce((sum,group,i)=>sum+((group.area??i)===zone?group.frames:0),0);
  const mapRevision=()=>scene.searchKey||scene.sessions.map(s=>s.sha256).join(".");
  const scopeFrames=()=>scope==="outside"?totals(0):scope==="inside"?totals(1):scene.frames;
  const liveResults=()=>canSearch() && scan && selectedExample==="online" && scan.revision===mapRevision();
  async function requestScan(op,data) {
    if (!token) throw Error("正在连接工作台，请稍后重试");
    const response=await fetch("/api/mapping/sahi/"+op,{method:"POST",cache:"no-store",
      headers:{"Content-Type":"application/json","X-Collector-Token":token},
      body:JSON.stringify(data),signal:AbortSignal.timeout(20000)});
    const job=await response.json();
    if(!response.ok) throw Error(job.error || "切片检索失败");
    return job;
  }
  function updateControls() {
    const busy=!!scan?.busy;
    $("rescan-tools").hidden=!canSearch();
    $("rescan-start").hidden=busy;
    $("rescan-stop").hidden=!busy;
    $("rescan-stop").disabled=!scan?.handle || scan.stopping;
    queryBox.disabled=threshold.disabled=busy;
    $("room-batch").disabled=busy;
    if(chooser)chooser.disabled=busy;
    if(canSearch()) $("rescan-start").textContent="SAHI 重搜 · "+(scope==="outside"?"室外":scope==="inside"?"室内":"全部")+" "+scopeFrames()+" 帧";
  }
  function scanStatus(task,text) {
    task.text=text;
    if (liveResults() && scan===task) {
      $("room-description").textContent=text;
      updateControls();
    }
  }
  async function runScan(resume=null) {
    if (!canSearch() || scan?.busy) return;
    const query=queryBox.value.trim();
    if (!query || query.length>56) {
      queryBox.focus();
      $("room-description").hidden=false;
      $("room-description").textContent="请先输入物品名，例如绿色纸巾。";
      return;
    }
    const revision=mapRevision();
    const task=scan={busy:true,query,scope:scope||"all",threshold:Number(threshold.value),revision,items:[],text:"正在核对原图并连接重搜服务…"};
    selectedExample="online";filter();
    try {
      let job=resume || await requestScan("start",{query,threshold:task.threshold,revision,scope:task.scope});
      task.handle=job.handle;
      try {sessionStorage.setItem("jaka-indoor-job",JSON.stringify({handle:job.handle,query,threshold:task.threshold,revision,scope:task.scope}));} catch {}
      const started=performance.now();
      let failures=0;
      while(job.state!=="done") {
        if(job.error || job.state==="error") throw Error(job.error || "切片检索未完成");
        const stage=job.state==="locating"?"合并跨帧候选":job.state==="loading"?"正在加载模型":
          job.state==="running"?"GPU 切片检测":"检查缓存";
        const elapsed=Math.floor((performance.now()-started)/1000);
        const progress=stage+" · "+job.done+" / "+job.total+" 帧 · 已等候 "+Math.floor(elapsed/60)+" 分 "+elapsed%60+" 秒";
        scanStatus(task,failures?"网络暂时中断，正在重连…":task.stopping?"正在停止重搜…":progress);
        await new Promise(resolve=>setTimeout(resolve,900));
        try {
          job=await requestScan("status",{handle:task.handle});
          failures=0;
        } catch(e) {
          if (!(e instanceof TypeError || e.name==="TimeoutError") || ++failures>5) throw e;
        }
      }
      task.items=job.items;
      task.text=(job.cached===job.total?"已缓存":"GPU 重搜")+" · "+job.done+" 帧 · "+job.tiles+" 个切片 · "+job.hitFrames+" 帧命中"+
        (job.cached?" · 缓存 "+job.cached+" 帧":"")+"\n"+job.sliceOnly+" 个框仅切片命中 · 按最高置信度降序";
    } catch(e) {
      task.error=true;
      task.reconnect=!!task.handle && (e instanceof TypeError || e.name==="TimeoutError");
      task.text=task.reconnect?"网络中断，请恢复连接后刷新页面以继续查看任务":e.message;
    } finally {
      task.busy=false;
      if(!task.reconnect) try {sessionStorage.removeItem("jaka-indoor-job");} catch {}
      updateControls();
      if (liveResults()) {filter(); if(rows.length) focusRows();}
    }
  }
  $("rescan-start").onclick=()=>runScan();
  $("rescan-stop").onclick=async()=>{
    const task=scan;
    if(!task?.busy || !task.handle || task.stopping) return;
    task.stopping=true;
    scanStatus(task,"正在停止重搜…");
    try {await requestScan("stop",{handle:task.handle});}
    catch(e) {if(task.busy){task.stopping=false;scanStatus(task,"停止请求未确认，请重试");}}
  };
  queryBox.addEventListener("keydown",e=>{
    if (e.key==="Enter" && !e.isComposing && canSearch() && !/^#?\d+$/.test(queryBox.value.trim())) {
      e.preventDefault();runScan();
    }
  });
  threshold.onchange=()=>{if(liveResults()) runScan();};
  function restoreScan(){
    if(!canSearch() || scan) return;
    let saved;
    try {saved=JSON.parse(sessionStorage.getItem("jaka-indoor-job"));} catch {}
    if(!saved || saved.revision!==mapRevision() || !saved.handle) return;
    queryBox.value=saved.query;
    threshold.value=saved.threshold.toFixed(2);
    scope=["inside","outside"].includes(saved.scope)?saved.scope:"";
    runScan({handle:saved.handle,state:"checking",done:0,total:scopeFrames()});
  }
  function filter(preferred) {
    if(!scene) return;
    const query = $("room-query").value.toLowerCase().trim();
    const group=$("room-examples");
    group.replaceChildren();
    const three=view==="three", combined=source==="combined";
    const filters=combined ? [["","全部"],["outside","室外"],["inside","室内"]] :
      three ? [["","全部"], ...Object.keys(scene.examples || {}).map(k=>[k,k])] : [];
    if(filters.length>1) for (const [key,title] of filters) {
      const el=button(title,()=>{
        if (combined) {
          scope=key;
          selectedExample="";
        } else selectedExample=key;
        if(three && !combined) $("room-query").value="";
        filter();
        if(combined && (scope==="inside" || $("room-query").value)) focusRows();
        else fit();
      });
      el.setAttribute("aria-pressed",String((combined?scope:selectedExample)===key));
      el.disabled=!!scan?.busy;
      group.append(el);
    }
    updateControls();
    const online=liveResults();
    const matches = o => [o.name,o.phrase,o.label,o.id,o.uid].some(v=>String(v||"").toLowerCase().includes(query));
    const list=$("room-list");
    const pool=three && !combined && selectedExample ? scene.examples[selectedExample] :
      online ? scan.items : scene.objects;
    const session=scope==="inside"?1:scope==="outside"?0:null;
    const inScope=o=>!combined || session===null || o.session===session;
    if(combined) {
      const indoor=scene.sessions.find((s,i)=>(s.area??i)===1 && s.captures)||{};
      $("room-browse").hidden=session!==1 || !indoor.captures?.length;
      const count=scene.objects.filter(inScope).length;
      const frames=session===null?scene.frames:totals(session);
      $("room-count").textContent=count+(session===1?" 个物体":" 条记录")+" · "+frames+" 组 RGB-D";
      $("room-help").textContent=scene.compare?"绿 新增 · 橙 移动 · 红 原位置或消失 · 灰 未变":
        session===null?"室外 "+totals(0)+" 组 · 室内 "+totals(1)+" 组":"拖动平移 · 滚轮缩放";
      $("scene-id").textContent=["室外","室内"][session] || "室外 + 室内";
    }
    rows=pool.filter(o=>inScope(o) && (online || matches(o)));
    if (online) rows.sort((a,b)=>b.score-a.score);
    list.replaceChildren();
    $("room-total").textContent=(draft?"本批记录 · ":online||three&&selectedExample?"待核实 · ":"已建图 · ")+rows.length;
    const hint=$("room-description");
    hint.dataset.live=String(!!online && !scan.error);
    hint.textContent=online?scan.text:"";
    hint.hidden=!hint.textContent;
    for(const item of rows) {
      const row=button("",()=>{choose(item); if(item.xyz && !hits.some(h=>h.o===item)) centre(item,2);});
      const stats=online?pct(item.score):item.evidence.length+" 张";
      if (online) row.dataset.score=item.score;
      for (const value of [item.id,online && !scope ? (item.session?"室内 · ":"室外 · ")+item.name:item.name,stats]) {
        const span=document.createElement("span");
        span.textContent=value;
        row.append(span);
      }
      if(combined) row.dataset.room=item.session?"in":"out";
      list.append(row);
    }
    if(!rows.length) list.textContent=online?(scan.busy || scan.error?"":"未达到置信度阈值，可降低阈值再试。"):
      canSearch() && query?"地图索引未收录。点击 SAHI 重搜或按回车检索原图。":"未找到匹配物体";
    choose(rows.find(o=>o.id===preferred)||rows[0]);
  }
  function centre(item,factor) {
    if(!item?.xyz || !center.length || (view==="three" && !cloud)) return;
    zoom=Math.max(zoom,factor);
    offset=projected(item.xyz).map(a=>-a*baseScale*zoom);
    schedule();
  }
  function focusRows(){
    if (view==="three" && !cloud) return;
    const pts=rows.map(o=>o.xyz).filter(Boolean);
    if (!pts.length) return;
    // On scene switches the scheduled frame may still have the other view's scale.
    if (!canvas.clientWidth || !canvas.clientHeight) return;
    draw();
    if (view==="three") {
      const screen=pts.map(projected);
      const ranges=[0,1].map(i=>[Math.min(...screen.map(p=>p[i])),Math.max(...screen.map(p=>p[i]))]);
      zoom=Math.min(18,...ranges.map(([a,b],i)=>(i?canvas.clientHeight-100:canvas.clientWidth-80)/((b-a+3)*baseScale)));
      zoom=Math.max(1,zoom);
      offset=ranges.map(([a,b])=>-(a+b)*.5*baseScale*zoom);
      schedule();return;
    }
    const bounds=[0,1].map(i=>[Math.min(...pts.map(p=>p[i])),Math.max(...pts.map(p=>p[i]))]);
    zoom=Math.min(15,...bounds.map(([a,b],i)=>(i?canvas.clientHeight-120:canvas.clientWidth-110)/((b-a+3)*baseScale)));
    centre({xyz:bounds.map(([a,b])=>(a+b)/2)},1);
  }
  function choose(item) {
    picked = item;
    page = 0;
    $("room-evidence").hidden = !item;
    schedule();
    if (!item) {
      ++imageEpoch;
      $("room-full").href = "http://"+location.hostname+":18147/#"+view;
      return;
    }
    const list = $("room-list");
    Array.from(list.children).forEach((el,i) => {
      el.setAttribute("aria-pressed", rows[i] === item);
      if (rows[i] === item) el.scrollIntoView({block:"nearest"});
    });
    $("room-name").textContent = item.name+" "+item.id+(source==="combined"?(item.session?" · 室内":" · 室外"):"");
    $("room-position").textContent = item.xyz ? item.xyz.map((p,i)=>"XYZ"[i]+" "+p.toFixed(2)).join("   ")+" m" : "无可靠空间坐标";
    $("room-locate").disabled = !item.xyz || (view==="three" && !cloud);
    const example = {"鼠标":"mouse","绿色纸巾盒":"tissue","白色保温杯":"thermos"}[selectedExample];
    $("room-full").href = "http://"+location.hostname+":18147/#" + (example ? "sahi-"+example : view+"-"+item.id.slice(1));
    evidence();
  }
  async function evidence() {
    const seq = ++imageEpoch, entries = picked.evidence, entry = entries[page];
    $("room-photo").hidden = true;
    const scores=$("rescan-score");
    scores.hidden=!entry?.mode;
    if (!scores.hidden) scores.textContent="切片 "+pct(entry.slice)+" · 整图 "+pct(entry.whole)+" · "+(entry.mode==="slice"?"切片框":"整图框");
    $("room-date").textContent = entry ? "正在读取照片…" : "此点位没有关联照片";
    $("room-prev").disabled = $("room-next").disabled = entries.length < 2;
    if (!entry) return;
    const image = new Image();
    image.src = offline ? offline.photo(view,entry.frame) : source ? assets+"/rgb/"+entry.frame+".jpg" :
      url((view==="three"?"rgb/":"hall/")+entry.frame+".jpg");
    try {
      await image.decode();
      if (seq !== imageEpoch) return;
      const photo = $("room-image");
      photo.width = image.naturalWidth;
      photo.height = image.naturalHeight;
      const c = photo.getContext("2d"), [l,t,r,b] = entry.box;
      c.drawImage(image,0,0);
      for (const [width,color] of [[8,"#0a1c3099"],[4,"#ffbd44"]]) {
        c.strokeStyle = color;
        c.lineWidth = width;
        c.strokeRect(l,t,r-l,b-t);
      }
      $("room-photo").hidden = false;
      $("room-date").textContent = (page+1)+" / "+entries.length+" · "+entry.date;
    } catch {
      if (seq === imageEpoch) $("room-date").textContent = "照片读取失败，请刷新";
    }
  }
  function local(p) {
    const {origin,axes} = scene.model;
    if (p.length===2) p=[...p,.12];
    return [0,1,2].map(i => axes.reduce((v,row,j) => v+row[i]*(p[j]-origin[j]),0));
  }
  function projected(p) {
    if (view !== "three") return [p[0]-center[0], center[1]-p[1]];
    const [x,y,z] = local(p);
    return [Math.cos(yaw)*x-Math.sin(yaw)*y,
      -Math.sin(tilt)*(Math.sin(yaw)*x+Math.cos(yaw)*y)-Math.cos(tilt)*(z-1.1)];
  }
  function cloudBounds(pos,unit) {
    const a=Math.cos(-1.04),b=Math.sin(-1.04),c=Math.cos(1.05),d=Math.sin(1.05);
    let u=0,v=0;
    for(let i=0;i<pos.length;i+=3) {
      const x=pos[i]*unit,y=pos[i+1]*unit,z=pos[i+2]*unit;
      u=Math.max(u,Math.abs(a*x-b*y));
      v=Math.max(v,Math.abs(d*(b*x+a*y)+c*(z-1.1)));
    }
    return [2*u+2,2*v+2];
  }
  // Keep the same density throughout rotation, pan, wheel zoom and pointer release.
  // A separate depth-tested surface leaves labels and hit tests on the 2D overlay.
  let gpu, software;
  function pointDiameter(scale) {
    return Math.min(36, Math.max(2, scale * scene.model.spacing_m * 1.65));
  }
  function makeCloudLayer() {
    const layer=document.createElement("canvas");
    const gl=layer.getContext("webgl2",{antialias:false,failIfMajorPerformanceCaveat:true});
    if(!gl)return null;
    // A CPU-emulated GPU is much slower than the dedicated software path here.
    const debug=gl.getExtension("WEBGL_debug_renderer_info");
    if(debug&&/swiftshader|llvmpipe|software|basic render/i.test(gl.getParameter(debug.UNMASKED_RENDERER_WEBGL)))return null;
    const program=gl.createProgram();
    function shader(type,code) {
      const part=gl.createShader(type);
      gl.shaderSource(part,code);
      gl.compileShader(part);
      if(!gl.getShaderParameter(part,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(part));
      gl.attachShader(program,part);
      gl.deleteShader(part);
    }
    shader(gl.VERTEX_SHADER,`#version 300 es
      layout(location=0) in vec3 xyz;
      layout(location=1) in vec3 rgb;
      uniform vec4 angles;
      uniform vec4 screen;
      uniform vec4 params;
      out vec3 color;
      void main(){
        vec3 p=xyz*params.x;
        float row=dot(angles.yx,p.xy);
        vec2 uv=vec2(dot(vec2(angles.x,-angles.y),p.xy),angles.w*row+angles.z*(p.z-1.1));
        float z=angles.w*p.z-angles.z*row;
        gl_Position=vec4(screen.xy+screen.zw*uv,-z*params.y,1.);
        if(p.z>params.z)gl_Position.z=2.;
        gl_PointSize=params.w;
        color=rgb;
      }`);
    shader(gl.FRAGMENT_SHADER,`#version 300 es
      precision highp float;
      in vec3 color;
      out vec4 pixel;
      void main(){
        vec2 uv=gl_PointCoord*2.-1.;
        if(dot(uv,uv)>1.)discard;
        pixel=vec4(color,1.);
      }`);
    gl.linkProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0,0,0,0);
    const [angles,screen,params]=["angles","screen","params"].map(k=>gl.getUniformLocation(program,k));
    const buffers=[gl.createBuffer(),gl.createBuffer()];
    const maxSize=gl.getParameter(gl.ALIASED_POINT_SIZE_RANGE)[1];
    let uploaded;
    layer.style.cssText="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:-1";
    layer.setAttribute("aria-hidden","true");
    layer.addEventListener("webglcontextlost",()=>{layer.remove();gpu=null;schedule();});
    canvas.before(layer);
    return {layer,draw(w,h,cx,cy,s,unit,ceiling) {
      if(uploaded!==cloud.pos) {
        for(const [location,data,type] of [[0,cloud.pos,gl.SHORT],[1,cloud.rgb,gl.UNSIGNED_BYTE]]) {
          gl.bindBuffer(gl.ARRAY_BUFFER,buffers[location]);
          gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
          gl.enableVertexAttribArray(location);
          gl.vertexAttribPointer(location,3,type,location===1,0,0);
        }
        if(gl.getError()!==gl.NO_ERROR)throw Error("无法为点云分配显存");
        uploaded=cloud.pos;
      }
      if(layer.width!==canvas.width||layer.height!==canvas.height) {
        layer.width=canvas.width;layer.height=canvas.height;
      }
      gl.viewport(0,0,layer.width,layer.height);
      gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
      gl.uniform4f(angles,Math.cos(yaw),Math.sin(yaw),Math.cos(tilt),Math.sin(tilt));
      gl.uniform4f(screen,2*cx/w-1,1-2*cy/h,2*s/w,2*s/h);
      gl.uniform4f(params,unit,1/(60000*unit),ceiling,Math.min(maxSize,pointDiameter(s)*layer.width/w));
      gl.drawArrays(gl.POINTS,0,cloud.n);
    }};
  }
  function renderCloud(w,h,cx,cy,s) {
    const unit=scene.model.unit_m || .001;
    const ceiling=$("cloud-ceiling").checked?32768*unit:2.33;
    if(gpu!==null) {
      try {
        if(!gpu)gpu=makeCloudLayer();
        if(gpu) {
          gpu.layer.hidden=false;
          gpu.draw(w,h,cx,cy,s,unit,ceiling);
          return;
        }
      } catch(error) {
        gpu?.layer.remove();gpu=null;
        console.warn("使用软件点云渲染",error);
      }
    }
    // Software fallback. Reuse the buffers and reject off-screen points before
    // rasterization. Compute disk spans only once per frame.
    const {pos,rgb}=cloud;
    const k=Math.min(1,1800/w,1100/h);
    const W=Math.ceil(w*k), H=Math.ceil(h*k);
    if(!software||cloudCanvas.width!==W||cloudCanvas.height!==H) {
      cloudCanvas.width=W;cloudCanvas.height=H;
      const image=cloudCtx.createImageData(W,H);
      software={image,colors:new Uint32Array(image.data.buffer),depth:new Float32Array(W*H)};
    }
    const {image,colors,depth}=software;
    colors.fill(0);depth.fill(-Infinity);
    const a=Math.cos(yaw), b=Math.sin(yaw), c=Math.cos(tilt), d=Math.sin(tilt);
    const diameter=Math.max(2,Math.round(pointDiameter(s)*k)),radius=diameter/2;
    const spans=[];
    for(let j=0;j<diameter;j++) {
      const half=Math.sqrt(radius*radius-(j+.5-radius)**2);
      spans.push(Math.floor(radius-half+.5));
    }
    const maxZ=ceiling/unit, scale=s*k*unit;
    const ox=cx*k-radius+.5, oy=(cy+s*c*1.1)*k-radius+.5;
    for(let i=0;i<pos.length;i+=3) {
      const z=pos[i+2];
      if(z>maxZ)continue;
      const x=pos[i],y=pos[i+1],X=Math.floor(ox+scale*(a*x-b*y));
      if(X>=W||X+diameter<=0)continue;
      const row=b*x+a*y,Y=Math.floor(oy-scale*(d*row+c*z));
      if(Y>=H||Y+diameter<=0)continue;
      const dist=d*z-c*row;
      if(diameter===2) {
        const p=Y*W+X;
        if(X>=0&&Y>=0&&dist>depth[p]) {
          depth[p]=dist;
          colors[p]=0xff000000|(rgb[i+2]<<16)|(rgb[i+1]<<8)|rgb[i];
        }
        continue;
      }
      const color=0xff000000|(rgb[i+2]<<16)|(rgb[i+1]<<8)|rgb[i];
      for(let j=Math.max(0,-Y);j<diameter&&Y+j<H;j++) {
        const line=(Y+j)*W, end=line+Math.min(W,X+diameter-spans[j]);
        for(let p=line+Math.max(0,X+spans[j]);p<end;p++){
          if(dist>depth[p]) {depth[p]=dist;colors[p]=color;}
        }
      }
    }
    // Many points project to the same pixel in the overview. Resolve depth at
    // their centres first, then expand to 2x2, working backwards in-place.
    if(diameter===2) {
      for(let y=H-1;y>=0;y--)for(let x=W-1,p=y*W+x;x>=0;x--,p--) {
        let near=depth[p],src=p;
        if(x&&depth[p-1]>near){near=depth[p-1];src=p-1;}
        if(y&&depth[p-W]>near){near=depth[p-W];src=p-W;}
        if(x&&y&&depth[p-W-1]>near)src=p-W-1;
        colors[p]=colors[src];
      }
    }
    cloudCtx.putImageData(image,0,0);
    ctx.drawImage(cloudCanvas,0,0,w,h);
  }
  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    if(canvas.width!==Math.round(w*ratio))canvas.width=Math.round(w*ratio);
    if(canvas.height!==Math.round(h*ratio))canvas.height=Math.round(h*ratio);
    ctx.setTransform(ratio,0,0,ratio,0,0);
    ctx.clearRect(0,0,w+1,h+1);
    if(gpu)gpu.layer.hidden=!scene||view!=="three"||!cloud;
    if (!scene || (view==="three" && !cloud)) return;
    const plan = scene.plan;
    let left = plan.left, top = plan.top, dx = plan.width*plan.cell, dy = plan.height*plan.cell;
    if (view==="map") {
      const objects=scene.objects.filter(o=>o.xyz);
      const xs=objects.map(o=>o.xyz[0]), ys=objects.map(o=>o.xyz[1]);
      if (!xs.length || (source && source!=="combined")) {
        xs.push(plan.origin_x,plan.origin_x+picture.width*plan.resolution);
        ys.push(plan.origin_y,plan.origin_y+picture.height*plan.resolution);
      }
      if (source==="combined") {
        // Keep the same centre when toggling the source grid and the display layer.
        const [x0,y0,x1,y1]=plan.extent_px || [0,0,picture.width,picture.height];
        xs.push(plan.origin_x+x0*plan.resolution,plan.origin_x+x1*plan.resolution);
        ys.push(plan.origin_y+(picture.height-y1)*plan.resolution,plan.origin_y+(picture.height-y0)*plan.resolution);
      }
      left = Math.min(...xs)-2;
      top = Math.max(...ys)+2;
      dx = Math.max(...xs)-left+2;
      dy = top-Math.min(...ys)+2;
    }
    if (view==="three" && scene.model.unit_m) {
      if (!cloud.extent) cloud.extent=cloudBounds(cloud.pos,scene.model.unit_m);
      [dx,dy]=cloud.extent;
      left=-dx/2;top=dy/2;
    }
    center = [left+dx/2,top-dy/2];
    const nextScale=Math.max(1,Math.min((w-52)/dx,(h-92)/dy));
    if (nextScale!==baseScale) offset=offset.map(value=>value*nextScale/baseScale);
    baseScale=nextScale;
    const cx = w/2+offset[0], cy = h/2+offset[1], s = baseScale * zoom;
    if (view==="three") {
      renderCloud(w,h,cx,cy,s);
      if (!$("cloud-marks").checked) {hits=[];return;}
    }
    else {
      const m = plan.resolution;
      ctx.imageSmoothingEnabled = m*s*ratio<1;
      ctx.imageSmoothingQuality="medium";
      if (source && !finish) {
        ctx.fillStyle="#ccc";
        ctx.fillRect(0,0,w,h);
      }
      ctx.drawImage(picture,cx+(plan.origin_x-center[0])*s,cy+(center[1]-plan.origin_y-picture.height*m)*s,
                    picture.width*m*s,picture.height*m*s);
      if(overlay?.walls) ctx.drawImage(overlay.walls,cx+(plan.origin_x-center[0])*s,
        cy+(center[1]-plan.origin_y-picture.height*m)*s,picture.width*m*s,picture.height*m*s);
    }
    if(overlay){
      ctx.strokeStyle="#843bce";ctx.lineWidth=2;
      for(const point of overlay.points){
        const [u,v]=projected(point);
        ctx.beginPath();ctx.arc(cx+s*u,cy+s*v,6,0,Math.PI*2);ctx.stroke();
      }
    }
    ctx.font = '600 13px "Microsoft YaHei",sans-serif';
    hits = [];
    const labels = [];
    for (const o of [picked,...rows.filter(o=>o!==picked)]) {
      if (!o?.xyz) continue;
      const [u,v] = projected(o.xyz), x = cx+s*u, y = cy+s*v;
      if (x<0 || y<0 || x>w || y>h) continue;
      const active = o===picked, radius = active ? 7 : view==="three" ? 3 : Math.min(5,2.6+zoom*.6);
      hits.push({o,x,y,radius,active});
    }
    for (const {o,x,y,active} of hits) {
      if (!active && (view==="three" || labels.length>=Math.min(20,7*zoom))) continue;
      const tag=liveResults() ? o.id+" · "+pct(o.score) : o.name;
      const width = ctx.measureText(tag).width+16;
      const l = Math.max(2,Math.min(w-width-2,x-width/2));
      for(const t of [y-38,y+12]) {
        if (t<2 || t+24>h-2) continue;
        if (!active && (labels.some(b=>Math.abs(t-b.t)<30 && b.l<l+width+8 && l<b.l+b.width+8) ||
            hits.some(p=>p.x>l-7 && p.x<l+width+7 && p.y>t-7 && p.y<t+31))) continue;
        labels.push({l,t,width,tag,active});
        break;
      }
    }
    for (const {x,y,radius,active,o} of [...hits].reverse()) {
      if (active) {
        ctx.beginPath();ctx.arc(x,y,16,0,Math.PI*2);
        ctx.fillStyle="#ffc06042";ctx.fill();
      }
      ctx.beginPath();ctx.arc(x,y,radius,0,Math.PI*2);
      ctx.fillStyle=scene.compare?({new:"#12a368",moved:"#ec8414",missing:"#db3e46"}[o.change]||"#8f9ca7"):active?"#ef9308":liveResults()?"#7951bc":draft?"#008277":o.session?"#1264a5":"#008277";
      ctx.fill();ctx.lineWidth=active?2:1.6;ctx.strokeStyle=active?"#fff4cc":"#ffffff";ctx.stroke();
    }
    for (const {l,t,width,tag,active} of labels.reverse()) {
      ctx.fillStyle=active?"#ffcb6b":"#ffffffef";
      ctx.beginPath();ctx.roundRect(l,t,width,24,6);ctx.fill();
      ctx.strokeStyle=active?"#dd8808":"#bccacb";ctx.lineWidth=1;ctx.stroke();ctx.fillStyle="#163249";
      ctx.fillText(tag,l+8,t+17);
    }
  }
  function scale(factor, x=0, y=0) {
    const before = zoom;
    zoom = Math.min(22,Math.max(.5,zoom*factor));
    offset=[x+(offset[0]-x)*zoom/before,y+(offset[1]-y)*zoom/before];
    schedule();
  }
  canvas.onpointerdown = e => {
    if (!scene || !e.isPrimary || (view==="three" && !cloud)) return;
    canvas.setPointerCapture(e.pointerId);
    gesture = {x:e.clientX,y:e.clientY,yaw,tilt,offset};
    if (view==="three" && scene.model.unit_m) {
      const u=-offset[0]/(baseScale*zoom),v=offset[1]/(baseScale*zoom*Math.sin(tilt));
      const [ox,oy]=scene.model.origin;
      gesture.pivot=[ox+u*Math.cos(yaw)+v*Math.sin(yaw),oy-u*Math.sin(yaw)+v*Math.cos(yaw),1.1];
    }
  };
  canvas.onpointermove = e => {
    if (!gesture || !e.isPrimary) return;
    const dx=e.clientX-gesture.x,dy=e.clientY-gesture.y;
    if (view==="three" && !e.shiftKey) {
      yaw=gesture.yaw+dx*.006;
      tilt=Math.max(.04,Math.min(1.57,gesture.tilt+dy*.006));
      if (gesture.pivot) offset=projected(gesture.pivot).map(a=>-a*baseScale*zoom);
    } else offset=[gesture.offset[0]+dx,gesture.offset[1]+dy];
    schedule();
  };
  canvas.onpointerup = e => {
    if (!gesture || !e.isPrimary) return;
    if (Math.hypot(e.clientX-gesture.x,e.clientY-gesture.y)<5) {
      let best = 16, target;
      for (const hit of hits) {
        const d=Math.hypot(hit.x-e.offsetX,hit.y-e.offsetY);
        if (d<best) {best=d;target=hit.o;}
      }
      if (target) choose(target);
    }
    gesture=null;schedule();
  };
  canvas.onpointercancel = canvas.onlostpointercapture = () => {gesture=null;schedule();};
  $("cloud-marks").onchange=$("cloud-ceiling").onchange=schedule;
  canvas.onwheel = e => {
    e.preventDefault();
    scale(Math.exp(-.001*e.deltaY),e.offsetX-canvas.clientWidth/2,e.offsetY-canvas.clientHeight/2);
  };
  $("room-locate").onclick = () => {
    if (!picked?.xyz) return;
    zoom=Math.max(zoom,2.4);
    offset=projected(picked.xyz).map(a=>-a*baseScale*zoom);
    schedule();
  };
  $("room-reset").onclick=()=>scope==="inside" && rows.length ? focusRows() : fit();
  $("room-in").onclick=()=>scale(1.35);
  $("room-out").onclick=()=>scale(1/1.35);
  $("room-query").oninput=()=>{if(selectedExample==="online")selectedExample="";filter(); if(view==="map" && rows.length && rows.length<6 && $("room-query").value.trim())focusRows(); else if(!$("room-query").value) $("room-reset").onclick();};
  $("room-batch").onchange=()=>load("map",true);
  $("room-finish").onclick=()=>{finish=!finish;load("map",false,true);};
  $("boxfusion-view").onclick=()=>{
    requestedBatch=state.boxfusion?.batch_id||state.id||"";
    scene=null;
    view="map";
    desk.setMode("indoor");
  };
  $("room-refresh").onclick=()=>load(view,true);
  $("room-prev").onclick=()=>{page=(page+picked.evidence.length-1)%picked.evidence.length;evidence();};
  $("room-next").onclick=()=>{page=(page+1)%picked.evidence.length;evidence();};
  $("room-photo").onclick=()=>{
    const large=$("room-large"), photo=$("room-image");
    large.width=photo.width;large.height=photo.height;
    large.getContext("2d").drawImage(photo,0,0);
    $("room-caption").textContent=$("room-name").textContent+" · "+$("room-date").textContent;
    $("room-dialog").showModal();
  };
  $("room-close").onclick=()=>$("room-dialog").close();
  const captureIndex=$("capture-index");
  function showPair(n) {
    const part=scene.sessions.find(s=>s.captures), frames=part.captures;
    const {frame,date,xy}=frames[n];
    captureIndex.max=frames.length;
    captureIndex.value=n+1;
    $("capture-label").textContent=(draft?"本批":"室内")+"采集帧 · "+(n+1)+" / "+frames.length;
    $("capture-info").textContent=part.batch_id+" · "+date+" · X "+xy[0].toFixed(2)+"   Y "+xy[1].toFixed(2)+" m";
    $("capture-prev").disabled=n===0;
    $("capture-next").disabled=n===frames.length-1;
    const path=kind=>offline?kind+"/"+scene.pictures[frame]:assets+"/"+kind+"/"+frame+".jpg";
    $("capture-color").src=path("rgb");
    $("capture-depth").src=path("depth_preview");
  }
  $("room-browse").onclick=()=>{
    showPair(0);
    $("capture-dialog").showModal();
  };
  captureIndex.oninput=()=>showPair(captureIndex.valueAsNumber-1);
  $("capture-prev").onclick=()=>showPair(captureIndex.valueAsNumber-2);
  $("capture-next").onclick=()=>showPair(captureIndex.valueAsNumber);
  $("capture-close").onclick=()=>$("capture-dialog").close();
  $("capture-dialog").onkeydown=e=>{
    if (e.target===captureIndex) return;
    if (e.key==="ArrowLeft") $("capture-prev").click();
    if (e.key==="ArrowRight") $("capture-next").click();
  };
  for (const el of document.querySelectorAll("[data-scene]")) el.onclick=()=>load(el.dataset.scene);
  window.addEventListener("atlas-view",e=>switchScene(e.detail));
  function previewLink(){
    const match=/^#preview=(\d{8}-\d{6}-[a-f0-9]{6})$/.exec(location.hash);
    if(match && !offline)switchScene({draft:match[1]});
    else if(location.hash==="#objects" && !offline)switchScene({});
  }
  window.addEventListener("DOMContentLoaded",previewLink);
  window.addEventListener("hashchange",previewLink);
  window.addEventListener("atlas-new",()=>{
    if(!pinned && document.body.dataset.mode==="indoor" && source==="combined" && !scan?.busy)load(view,true);
  });
  if($("life-return"))$("life-return").onclick=()=>window.dispatchEvent(new CustomEvent("atlas-view",{detail:{}}));
  new ResizeObserver(schedule).observe(canvas);
  window.addEventListener("workspace-change",e=>{
    if (e.detail==="indoor") {
      if (!scene || view==="map" || !cloud) load(view);
      else schedule();
    } else { ++epoch; loading?.abort(); gesture=null; }
  });
})();
