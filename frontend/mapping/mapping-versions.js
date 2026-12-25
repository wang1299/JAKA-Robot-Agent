/* Version management shares the existing origin, session token and navigation bar. */
(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  if (!$("life-open")) return;
  const api="/api/mapping/life/";
  const labels={seen:"位置未变",new:"新增",moved:"移动",missing:"疑似消失",base:"初始记录",uncertain:"相似物体待核对"};
  const stages={manual:"分阶段处理",receiving:"同步原件",queued:"排队中",building:"BoxFusion 融合",reconstructing:"点云与漫游重建",downloading:"取回结果",
    failed:"推理失败",done:"待审核",partial:"部分完成"};
  const tabs=["当前地图","实时更新","更新审核","版本历史","版本对比","采集记录","物体记忆"];
  let info,page=0,busy=false,epoch=0,latest="",lastCheck=0;
  function el(tag,text,cls) {
    const node=document.createElement(tag);
    if(text!==null && text!==undefined)node.textContent=String(text);
    if(cls)node.className=cls;
    return node;
  }
  function box(cls,...children){const e=el("div",null,cls);e.append(...children);return e}
  function btn(text,on,cls=""){const e=el("button",text,cls);e.type="button";e.onclick=()=>safe(on);return e}
  function note(text){return el("p",text,"lv-muted")}
  function pick(options,selected){
    const e=el("select");
    for(const [v,t] of options)e.add(new Option(t,v));
    if(selected!==undefined)e.value=selected;
    return e;
  }
  function check(label,yes=false){
    const wrap=el("label"),field=el("input");field.type="checkbox";field.checked=yes;
    wrap.append(field,label);return wrap;
  }
  function tag(text){return el("span",text,"lv-tag")}
  function card(...children){const a=el("article");a.append(...children);return a}
  function link(text,href){const a=el("a",text);a.href=href;a.target="_blank";a.rel="noopener";return a}
  const panel=el("section",null,"lv-panel");
  panel.hidden=true;panel.setAttribute("aria-label","地图版本管理");
  const nav=box("lv-tabs"),body=el("div"),msg=el("div"),status=el("span");
  body.id="lv-content";msg.id="lv-msg";status.id="lv-link";
  panel.append(box("lv-head",el("strong","地图版本管理"),status,btn("刷新",()=>show(page)),btn("关闭 ×",close)),nav,msg,body);
  document.body.append(panel);
  tabs.forEach((text,i)=>nav.append(btn(text,()=>show(i))));
  function close(){panel.hidden=true;epoch++}
  function time(t){return new Date(t*1000).toLocaleString("zh-CN",{hour12:false})}
  function fmt(p){return p?.map(x=>Number(x).toFixed(2)).join(", ")+" m"}
  function gb(n){return (n/1073741824).toFixed(1)+" GB"}
  async function safe(f){
    if(busy)return;
    msg.textContent="";
    try{await f()}catch(e){msg.textContent=e.message||"操作失败，请刷新重试"}finally{busy=false}
  }
  async function call(path,data){
    const res=await fetch(api+path,{cache:"no-store",...(data?{method:"POST",
      headers:{"X-Collector-Token":token,"Content-Type":"application/json"},body:JSON.stringify(data)}:{})});
    const value=await res.json();
    if(!res.ok)throw Error(value.error||"暂时无法读取版本");
    return value;
  }
  function view(version,compare="",mode="map",uid=""){
    close();
    document.querySelector('[data-mode="indoor"][data-section-target]').click();
    window.dispatchEvent(new CustomEvent("atlas-view",{detail:{version,compare,view:mode,uid}}));
  }
  function head(v){
    const s=v.stats;
    return box("lv-row",box("lv-choices",el("h2",v.version),tag(v.reason),
      note(time(v.at)),note(v.parent?"基于 "+v.parent:"基线")),
      tag(v.archived?"已校验归档":"等待归档"),note("新增 "+(s.new||0)+" · 移动 "+(s.moved||0)+" · 隐退 "+(s.missing||0)));
  }
  function metrics(items){return box("lv-metrics",...items.map(([a,b])=>box("lv-metric",note(a),el("b",b))))}
  function walks(v){return v.walks.map(id=>link("漫游 · "+id,api+"batch/"+id+"/walk"))}
  function overview(){
    const v=info.versions[0],l=v.layers;
    body.append(card(head(v),metrics([["物体记录",v.objects],["RGB-D",v.frames+" 组"],["点云",v.points.toLocaleString()+" 点"],
      ["树莓派剩余",gb(info.free)],["八卡机剩余",info.connection.free?gb(info.connection.free):"离线"]]),
      box("lv-choices",...Object.entries({slam:"SLAM",objects:"拟物体",cloud:"点云",tour:"漫游",search:"SAHI"}).map(([k,t])=>tag(t+" "+l[k]))),
      box("lv-tools",btn("查看地图",()=>view(""),"primary"),btn("三维点云",()=>view("","","three")),
        link("基线漫游","/mapping-tour"),...walks(v))),
      card(el("h3","数据保留"),note("树莓派保留全部原件，八卡机校验后归档。未启用自动清理。"),
        note("发布与回退只影响工作台。启用底盘导航地图仍需单独操作。"),
        btn("查看采集记录",()=>show(5))));
  }
  async function publish(data,question) {
    if(!confirm(question+"\n不会切换底盘导航图。"))return;
    busy=true;msg.textContent="正在写入独立版本，请稍候…";
    const r=await call("publish",{...data,confirmed:true});
    await show(0);msg.textContent="已发布 "+r.current+"，原版本保留。";
  }
  function history(){
    for(const v of info.versions){
      const actions=box("lv-tools",btn("二维地图",()=>view(v.version)),btn("三维点云",()=>view(v.version,"","three")),...walks(v));
      if(v.parent)actions.append(btn("与上版对比",()=>view(v.version,v.parent)));
      if(v.version!==info.current)actions.append(btn("恢复到此版本",()=>publish({base:info.current,rollback:v.version},
        "将 "+v.version+" 恢复为一个新版本，保留全部历史记录？"),"warning"));
      body.append(card(head(v),note(v.objects+" 条物体 · "+v.frames+" 组 RGB-D · "+v.points.toLocaleString()+" 点"),actions));
    }
  }
  function compare(){
    if(info.versions.length<2){body.append(card(el("h3","当前只有基线版本"),note("审核发布下一批扫描后，可在这里对比任意两个版本。")));return}
    const versions=info.versions.map(v=>[v.version,v.version+" · "+time(v.at)]);
    const old=pick(versions,versions[1][0]),current=pick(versions,versions[0][0]);
    function open(mode){if(old.value===current.value)throw Error("请选择两个不同的版本");view(current.value,old.value,mode)}
    body.append(card(el("h2","对比物体变化"),box("lv-tools",old,el("span","→"),current),
      box("lv-tools",btn("二维叠加",()=>open("map"),"primary"),btn("三维叠加",()=>open("three"))),
      note("绿色为新增，橙色为移动后位置，红色为原位置或消失，灰色为未变。")));
  }
  function photo(url,rect){
    const c=el("canvas");c.width=480;c.height=300;c.tabIndex=0;
    c.title="点击放大，点击空白处还原";
    const i=new Image();i.onload=()=>{
      c.height=c.width*i.height/i.width;
      const x=c.getContext("2d"),k=c.width/i.width;
      x.drawImage(i,0,0,c.width,c.height);
      if(rect){x.strokeStyle="#ff4828";x.lineWidth=2.4;x.strokeRect(rect[0]*k,rect[1]*k,(rect[2]-rect[0])*k,(rect[3]-rect[1])*k)}
    };i.src=url;return c;
  }
  const path=id=>api+"batch/"+id+"/";
  function scans(){
    const current=new Set(info.versions[0].walks);
    if(page===5 && info.baseline)body.append(card(box("lv-row",el("h3","V1.0 · 室外与室内联合采集"),tag("基线")),
      note(info.baseline+" 组 RGB-D 与相机位姿 · 深度预览中近处较亮，黑色表示无有效深度。"),
      btn("逐帧查看",()=>frames({batch:"V1.0",frames:info.baseline}))));
    if(!info.scans.length && !body.children.length)body.append(card(note("尚无采集记录。")));
    for(const s of info.scans){
      if(page===2 && !["failed","partial","done"].includes(s.state))continue;
      const n=s.frames||0,u=s.uploaded||0;
      const bar=el("progress");bar.max=n||1;bar.value=u;
      const done=s.included||current.has(s.batch);
      const a=card(box("lv-row",el("h3",s.batch),tag(done?"已收录":(stages[s.state]||(n?"待归档":"仅 SLAM")))),
        note(n+" 组 RGB-D · 已核验传输 "+u+" 组"+(s.archived?" · "+time(s.archived)+" 归档":"")+
          (s.objects!=null?" · 识别 "+s.objects+" 条":"")));
      if(n)a.append(bar);
      if(s.error||s.note)a.append(el("p",s.error||s.note,"lv-warn"));
      const actions=box("lv-tools");
      if(n)actions.append(btn("逐帧查看",()=>frames(s)));
      if(s.can_preview)actions.append(btn("预览本批地图",()=>{
        close();window.dispatchEvent(new CustomEvent("atlas-view",{detail:{draft:s.batch}}));
      }));
      if(s.walk)actions.append(link("增量漫游 ↗",path(s.batch)+"walk"));
      if(["failed","partial"].includes(s.state))actions.append(btn("重试推理",async()=>{await call("retry",{batch:s.batch});await show(1)}));
      if(!done && ["done","partial"].includes(s.state))actions.append(btn("核对与发布",()=>align(s),"primary"));
      a.append(actions);
      if(page===1 && s.preview && !s.archived){
        a.append(note("SAHI 预览 · "+time(s.preview.at)+" · 本轮仅检测杯子、鼠标、椅子，不写入正式地图"));
        const list=box("lv-photos");
        for(const it of s.preview.items.slice(0,5))list.append(box("",note(it.label+" · "+Math.round(it.score*100)+"%"),photo(path(s.batch)+"rgb/"+it.frame,it.box)));
        if(!list.children.length)list.append(note("本组预览未检出目标"));
        a.append(list);
      }
      body.append(a);
    }
    if(!body.children.length)body.append(card(note("暂无待审核的扫描。")));
  }
  function frames(s){
    page=-1;body.replaceChildren();
    let n=0;
    const base=s.batch==="V1.0"?api+"baseline/":path(s.batch);
    const original=link("原始深度 PNG",""),color=link("彩色原图",""),pose=link("位姿 JSON","");
    const rgb=el("img"),depth=el("img"),detail=note(""),range=el("input");
    range.type="range";range.min=1;range.max=s.frames;range.value=1;range.style.width="min(42vw,600px)";
    async function go(i){
      n=Math.max(0,Math.min(s.frames-1,i));range.value=n+1;
      color.href=rgb.src=base+"rgb/"+n;depth.src=base+"depth_preview/"+n;
      original.href=base+"depth/"+n;pose.href=base+"frame/"+n;
      const at=n,row=await call(base.slice(api.length)+"frame/"+n);
      const p=row.chassis_xyz,xyz=row.pose_4x4.slice(0,3).map(r=>r[3]);
      if(at===n)detail.textContent=(n+1)+" / "+s.frames+" · "+time(row.timestamp)+
        (p?" · 底盘 X "+p[0].toFixed(3)+" m · Y "+p[1].toFixed(3)+" m · 朝向 "+(p[2]*180/Math.PI).toFixed(1)+"°":
          " · "+(row.session?"室内":"室外")+" · 相机 XYZ "+fmt(xyz));
    }
    range.onchange=()=>safe(()=>go(+range.value-1));
    body.append(card(el("h3",s.batch),box("lv-grid",box("",note("彩色原图"),rgb),box("",note("深度预览"),depth)),detail,
      box("lv-tools",btn("上一组",()=>go(n-1)),range,btn("下一组",()=>go(n+1)),btn("返回记录",()=>show(5))),
      box("lv-tools",color,original,pose)));
    return go(0);
  }
  async function align(s,overlay=null){
    page=-1;
    const base=info.current,area=pick([["1","室内"],["0","室外"]]);
    const geo=s.registration, ok=geo.verified && geo.error<=.18 && geo.yaw_error<=5;
    const pairs=[],grid=box("lv-grid"),counter=note("");
    const plans=await call("batch/"+s.batch+"/plan");
    const sources=[path(s.batch)+"raw",api+base+"/raw.png"];
    const layers=[plans.geometry,{resolution:plans.base.resolution,origin:[plans.base.origin_x,plans.base.origin_y]}];
    const redraw=[];
    function refresh(){
      for(const f of redraw)f();
      counter.textContent="已配对 "+pairs.filter(p=>p.length===2).length+" 组 · 下一步点击"+(pairs.at(-1)?.length===1?"右侧基线":"左侧新图");
    }
    sources.forEach((url,i)=>{
      const c=el("canvas",null,"align"),img=new Image(),g=layers[i];
      img.onload=()=>{
        c.width=img.width;c.height=img.height;
        const ctx=c.getContext("2d"),m=g.resolution,[x,y]=g.origin;
        redraw.push(()=>{
          ctx.drawImage(img,0,0);
          const size=Math.max(16,img.height/35);
          ctx.font="bold "+size+"px sans-serif";ctx.fillStyle=i?"#008676":"#e34a22";
          pairs.forEach((p,n)=>{if(!p[i])return;const a=(p[i][0]-x)/m,b=c.height-(p[i][1]-y)/m;
            ctx.beginPath();ctx.arc(a,b,size/4,0,7);ctx.fill();ctx.fillText(String(n+1),a+size*.35,b)});
        });
        c.onclick=e=>{
          const rect=c.getBoundingClientRect(),k=Math.min(rect.width/c.width,rect.height/c.height);
          const u=(e.clientX-rect.left-rect.width/2)/k+c.width/2,v=(e.clientY-rect.top-rect.height/2)/k+c.height/2;
          if(u<0||v<0||u>=c.width||v>=c.height)return;
          const point=[x+u*m,y+(c.height-v)*m];
          if(i===0 && pairs.at(-1)?.length!==1 && pairs.length<12)pairs.push([point]);
          else if(i===1 && pairs.at(-1)?.length===1)pairs.at(-1).push(point);
          refresh();
        };
        refresh();
      };
      img.src=url;grid.append(box("",note(i?"当前地图 · "+base:"新扫描 · "+s.batch),c));
    });
    body.replaceChildren(card(box("lv-row",el("h2","核对空间位置"),area),
      note("轨迹位置误差 P95 "+geo.error+" m · 航向误差 "+geo.yaw_error+"°"),
      note(overlay?"请确认建图处理页上核对过的墙线叠加，仅用于生成审核候选。选取地标后优先使用地标。":ok?"底盘图和轨迹校验通过，可直接生成候选。也可手动选择地标。":"请依次在左右图点击同一个墙角，再选另一对相距至少 1.5 米的地标。建议选三对。"),
      grid,counter,box("lv-tools",btn("撤销一组",()=>{pairs.pop();refresh()}),btn("生成审核候选",async()=>{
        if(pairs.some(p=>p.length!==2))throw Error("请先完成地标配对");
        busy=true;msg.textContent="核验深度与历史位置…";
        const d=await call("review",{batch:s.batch,base,area:+area.value,pairs,
          confirm_overlay:!!overlay&&!pairs.length,overlay});
        msg.textContent="";review(d);
      },"primary"))));
  }
  function review(d){
    body.replaceChildren(card(el("h2","审核 · "+d.batch),note("默认保留旧地图。只有明确选中的物体变化会写入新版本。单帧记录需要补扫。")));
    const old=new Map(d.prior.map(o=>[o.uid,o])),choices=[],names=[];
    for(const c of d.options){
      const item=c.item;
      const opts=[["skip","暂不处理"]];
      if(c.kind==="missing")opts.push(["retire","确认已消失，转入历史"]);
      else if(!c.weak){
        opts.push(["new","确认为新物体"]);
        const ids=new Set(c.alternatives.map(a=>a[2]));
        for(const it of [...d.prior].sort((a,b)=>Number(ids.has(b.uid))-Number(ids.has(a.uid)))){
          const dist=it.xyz?.length===3?Math.hypot(...it.xyz.map((x,i)=>x-item.xyz[i])).toFixed(2)+" m":"";
          opts.push([it.uid,(ids.has(it.uid)?"建议 · ":"")+"关联 "+it.name+" "+it.id+" · "+dist]);
        }
      }
      const select=pick(opts);choices.push(select);
      const rename=el("input");rename.placeholder="新增名称 · "+item.name;rename.maxLength=64;
      rename.setAttribute("aria-label","新增物体名称，留空沿用模型名称");names.push(rename);
      const photos=box("lv-photos"),prior=note("");
      function render(){
        rename.hidden=select.value!=="new";
        const prev=old.get(select.value)||old.get(c.target);
        prior.textContent=prev?"原位置 · "+prev.name+" "+prev.id+" · "+fmt(prev.xyz)+" · 最右为旧图":"";
        photos.replaceChildren(...item.evidence.slice(0,3).map(e=>photo(path(d.batch)+"rgb/"+e.frame,e.box)));
        if(prev?.evidence.length){
          const e=prev.evidence[0];photos.append(photo(api+d.base+"/rgb/"+e.frame+".jpg",e.box));
        }
      }
      select.onchange=render;render();
      const row=card(box("lv-row",box("lv-choices",tag(labels[c.kind]),el("strong",item.name),
        note(fmt(item.xyz)+" · "+item.evidence.length+" 次观测"+(c.weak?" · 单帧暂存":""))),box("lv-choices",rename,select)),prior,photos);
      row.className="lv-review "+c.kind;body.append(row);
    }
    const cloud=check("合并局部点云",true),raster=check("更新工作台 SLAM 底图（主版本）"),ack=check("已核对配准和以上选择");
    body.append(box("lv-row lv-sticky",box("lv-choices",cloud,raster,ack),btn("审核并发布",()=>{
      if(!ack.firstChild.checked)throw Error("请先核对配准与选择");
      const answers=choices.map(o=>o.value);
      return publish({batch:d.batch,key:d.key,base:d.base,cloud:cloud.firstChild.checked,raster:raster.firstChild.checked,choices:answers,names:names.map(e=>e.value.trim())},
        "发布 "+answers.filter(v=>v!=="skip").length+" 条物体变更并收录本批图像？");
    },"primary")));body.scrollTop=0;
  }
  async function memory(){
    const q=el("input"),items=box("lv-find"),details=box("");
    q.placeholder="物体名称或编号";
    const pool=new Map();
    body.append(card(el("h3","物体位置与观测历史"),q),items,details);
    function filter(){
      items.replaceChildren();
      for(const o of pool.values()){
        if(![o.name,o.uid,o.id].join(" ").toLowerCase().includes(q.value.trim().toLowerCase()))continue;
        items.append(btn(o.name+" "+o.id,async()=>{
          const events=await call("memory/"+o.uid);
          details.replaceChildren(...events.map(e=>{
            const obj=e.after||e.before;
            return card(box("lv-row",el("h3",e.version+" · "+obj.name),tag(e.kind==="missing"?"已隐退":labels[e.kind])),
              note(time(e.at)+" · "+fmt(obj.xyz)+" · 累计 "+obj.observations+" 次观测"),
              btn(e.kind==="missing"?"查看原位置":"在此版定位",()=>view(e.viewVersion||e.version,"","map",o.uid)));
          }));
          details.scrollIntoView({block:"nearest"});
        },"lv-chip"));
      }
    }
    q.oninput=filter;
    const objects=await call("objects");
    objects.forEach(o=>pool.set(o.uid,o));filter();
  }
  async function show(i){
    const request=++epoch;
    page=i;msg.textContent="";
    const d=await call("status");
    if(request!==epoch)return;
    info=d;
    status.textContent=d.connection.message;
    status.className=d.connection.online?"lv-tag":"lv-warn";
    [...nav.children].forEach((el,n)=>el.setAttribute("aria-pressed",n===i));
    const scroll=i===1?body.scrollTop:0;
    body.replaceChildren();
    await [overview,scans,scans,history,compare,scans,memory][i]();
    body.scrollTop=scroll;
  }
  function open(n=0){
    if($("drive-end") && !$("drive-end").hidden){alert("请先结束底盘控制");return}
    panel.style.top=document.querySelector(".mast").getBoundingClientRect().bottom+"px";
    panel.hidden=false;safe(()=>show(n));
  }
  window.addEventListener("process-review",event=>{
    const d=event.detail;
    panel.style.top=document.querySelector(".mast").getBoundingClientRect().bottom+"px";
    panel.hidden=false;
    safe(async()=>{
      info=await call("status");
      if(d.base!==info.current)throw Error("当前地图已变化，请重新核对");
      const s=info.scans.find(x=>x.batch===d.batch);
      if(!s||s.included||!["done","partial"].includes(s.state))throw Error("处理状态已变化，请刷新");
      await align(s,d.overlay);
    });
  });
  panel.addEventListener("keydown",e=>{if(e.key==="Escape")close();e.stopPropagation()});
  window.addEventListener("workspace-change",close);
  $("life-open").onclick=$("life-scene").onclick=()=>open();
  const progress=btn("同步中",()=>open(1),"button");
  progress.hidden=true;
  $("camera-status").before(progress);
  let recent;
  function renderStatus(){
    if(!recent || typeof state==="undefined")return;
    const s=recent.scans.find(x=>x.batch===state.id);
    const caption=!recent.connection.online?"本地暂存":s?.error?"查看异常":s?.included?"已收录":
      s?.state==="receiving"?"已传 "+s.uploaded+" 组":stages[s?.state]||"封存后自动归档";
    progress.hidden=!state.id;
    const names=[...new Set((s?.preview?.items||[]).map(x=>x.label))];
    progress.textContent=caption+(names.length && !s.archived?" · "+names.join("、"):"");
    progress.title="查看同步进度和候选物体";
    $("boxfusion-stage-text").textContent=caption;
  }
  window.addEventListener("mapping-state",renderStatus);
  async function watch(){
    if(document.hidden || busy || (panel.hidden&&document.body.dataset.mode==="process"))return;
    if(!panel.hidden){if(page===1)await safe(()=>show(1));return}
    if(latest && Date.now()-lastCheck<12000 && state.status!=="recording")return;
    try{
      const d=await call("status");lastCheck=Date.now();recent=d;renderStatus();
      window.dispatchEvent(new CustomEvent("process-settings",{detail:d.mode}));
      $("life-open").hidden=$("life-scene").hidden=false;
      $("life-open").textContent="版本 · "+d.current;
      if(latest && latest!==d.current)window.dispatchEvent(new CustomEvent("atlas-new",{detail:d.current}));
      latest=d.current;
    }catch{lastCheck=Date.now()}
  }
  watch();setInterval(watch,4500);
})();
