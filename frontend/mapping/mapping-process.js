"use strict";
(() => {
  const id=k=>document.getElementById("pp-"+k), api="/api/mapping/life/";
  const steps={input:"采集与质检",finish:"底图自动修整",cloud:"三维点云",box:"拟物体建模",sahi:"小物体补检",walk:"三维漫游",review:"配准与发布"};
  const targets={mouse:"鼠标",cup:"杯子",phone:"手机",bottle:"水瓶",paper:"纸巾盒",keys:"钥匙"};
  const desc={queued:"已排队",running:"处理中",done:"已完成",failed:"处理失败",waiting:"待处理",ready:"待审核",loading:"取回中"};
  const opt=id("options"), stage=id("preview"), log=id("log");
  const node=(t,text,cls)=>{const e=document.createElement(t);if(text!=null)e.textContent=text;if(cls)e.className=cls;return e};
  function button(text,fn){const b=node("button",text);b.onclick=fn;return b}
  function link(text,url){const a=node("a",text);a.href=url;a.target="_blank";a.rel="noopener";return a}
  function pick(fields,val,fn){
    const s=node("select");for(const [k,t] of Object.entries(fields))s.add(new Option(t,k));
    if(val!=null)s.value=val;s.onchange=()=>fn(s.value);return s;
  }
  function loadImage(src){return new Promise((ok,no)=>{const im=new Image();im.onload=()=>ok(im);im.onerror=()=>no(Error("图片未就绪，请刷新"));im.src=src})}
  function message(s,error=false){log.textContent=s;log.classList.toggle("error",error)}
  let refreshing=0,data,batch,chosen="",active="finish",strategy="adaptive",phrases=["mouse","cup"],signature="",flight=0,seq=0,working=false,afterSave=false;
  const current=()=>!$("pipeline").hidden;
  const endpoint=()=>api+"batch/"+chosen+"/";
  async function call(path,post){
    const r=await fetch(api+path,{cache:"no-store",signal:AbortSignal.timeout(20000),
      ...(post?{method:"POST",headers:{"X-Collector-Token":token,"Content-Type":"application/json"},body:JSON.stringify(post)}:{})});
    const d=await r.json();
    if(!r.ok)throw Error(d.error||"连接失败");return d;
  }
  function phase(k){
    const s=batch,e=s.stages?.[k],n=s.frames||0;
    if(k==="input")return [s.sealed?"done":"running",n+" 组 RGB-D · 核验传输 "+(s.uploaded||0)+" 组"];
    if(k==="finish")return [s.finished?"done":"waiting",s.finished?"原图与修整图对比":"保留原始 SLAM 底图"];
    if(k==="review")return [s.included?"done":canReview()?"ready":"waiting",s.included?"已收录至当前地图":"核对坐标与物体变化"];
    if(!e)return ["waiting",({cloud:"RGB-D 全帧投影",box:"BoxFusion",sahi:"SAHI 切片重搜",walk:"InfiniSplat v3"})[k]];
    const progress=e.total?e.n+" / "+e.total+({walk:" 块",sahi:" 次"}[k]||" 帧"):"等待计算资源";
    if(e.state==="done"&&!e.available)return ["loading",e.files?e.fetched+" / "+e.files+" 文件":"正在校验结果"];
    return [e.state,e.state==="done"?({box:e.objects+" 条物体记录",cloud:(e.points||0).toLocaleString()+" 个点",sahi:e.hits+" 个候选",walk:e.cameras+" 个视角"})[k]:
      e.error||(e.draining?"图像已回放 · 生成语义描述":e.state==="queued"?"等待上一阶段":progress)];
  }
  function canReview(){return ["partial","done"].includes(batch.state)&&!batch.pending}
  function choose(k){active=k;signature="";draw()}
  const busy=()=>working||batch.pending||["building","queued","downloading","reconstructing"].includes(batch.state);
  function draw(){
    const s=batch;
    id("steps").replaceChildren();
    if(!s){id("all").disabled=id("run").disabled=true;stage.replaceChildren(node("p","还没有建图批次，请先扫图并保存","pp-info"));return}
    let count=0;
    for(const [k,t] of Object.entries(steps)){
      const [p,note]=phase(k),e=s.stages?.[k];
      const b=button("",()=>choose(k));b.dataset.phase=p;b.setAttribute("aria-pressed",String(active===k));
      b.append(node("span",p==="done"?"✓":String(id("steps").children.length+1).padStart(2,"0"),"pp-num"),node("b",t),node("em",desc[p]),node("small",note));
      if(p==="done")count++;
      if(["loading","running"].includes(p)){
        const bar=node("progress");
        if(e?.total&&!e.draining&&p==="running"){bar.max=e.total;bar.value=e.n}
        if(p==="loading"&&e.files){bar.max=e.files;bar.value=e.fetched}
        if(k==="input"&&s.frames){bar.max=s.frames;bar.value=s.uploaded||0}
        b.append(bar);
      }
      id("steps").append(b);
    }
    const allDone=["box","cloud","walk","sahi"].every(k=>phase(k)[0]==="done" || k==="walk"&&s.frames<3);
    const off=!token||!s.sealed||!s.sha||s.included||busy();
    id("batch").disabled=working;
    id("count").textContent=count+" / 7";
    id("link").textContent=data.connection.message;
    id("link").className=data.connection.online?"ok":"";
    id("all").disabled=off||allDone;
    id("all").textContent=busy()?"处理中…":allDone?"已完成处理":"一键自动处理";
    const [p,note]=phase(active);
    id("title").textContent=steps[active];id("badge").textContent=desc[p];
    const run=id("run");
    run.hidden=active==="input"||active==="review";
    run.textContent=p==="failed"?"重试本阶段":p==="done"?"重新生成":({box:"生成拟物体地图",finish:"自动修整",cloud:"生成点云",sahi:"开始补检",walk:"生成漫游"})[active]||"开始";
    run.disabled=active==="finish"?working||!s.sealed:off||active==="walk"&&s.frames<3;
    run.onclick=()=>submit(active);
    if(!working)message(s.pending?"已提交，等待服务器确认":s.error||(!s.sealed?"采集中或未封存，保存后可处理":!s.frames?"此批仅有激光数据，可修整底图":
      !s.sha?"正在归档，完成后可提交处理":s.included?"已发布 · "+data.current:busy()?"八卡服务器 · "+(steps[s.active]||"等待处理")+"，可离开本页":
      canReview()?"请在配准与发布中核对。不会自动启用底盘地图。":"单击左侧阶段可单独运行，自动处理将补齐缺失阶段。"),!!s.error);
    const key=[chosen,active,p,s.revision,s.finished,s.sha,data.current,s.included,canReview()].join("|");
    const waiting=stage.querySelector(".pp-progress");
    if(waiting)waiting.textContent=note+" · "+desc[p];
    if(signature!==key){
      signature=key;
      const ix=++seq;
      render(ix).catch(e=>{if(ix===seq)stage.replaceChildren(node("div",e.message,"pp-info"))});
    }
  }
  async function refresh(force=false){
    if(refreshing&&!force)return;
    const f=++flight;refreshing=f;
    try{
      const r=await call("status");
      if(f!==flight||!current())return;
      data=r; const old=chosen;
      batch=r.scans.find(s=>s.batch===chosen)||r.scans[0];chosen=batch?.batch||"";
      if(old!==chosen||force||r.scans.length!==id("batch").options.length){
        id("batch").replaceChildren(...r.scans.map(s=>new Option(s.batch+" · "+(s.frames||0)+" 组",s.batch)));
        id("batch").value=chosen;signature="";
      }
      draw();
    }catch(e){if(f===flight)message("连接中断，保留当前预览 · "+e.message,true)}
    finally{if(refreshing===f)refreshing=0}
  }
  async function submit(task){
    if(working||!batch)return;
    if(!phrases.length&&(task==="sahi"||task==="auto"))return message("请选择至少一种补检目标",true);
    if(batch.stages?.[task]?.available&&!confirm("重新生成当前阶段？旧结果留在历史处理目录中。"))return;
    working=true;flight++;draw();message("正在提交…");
    try{
      await call("process",{batch:chosen,task,revision:batch.revision||0,strategy,targets:phrases.length?phrases:["mouse"]});
      working=false;await refresh(true);
    }catch(e){working=false;draw();message(e.message,true)}
  }
  id("batch").onchange=()=>{
    chosen=id("batch").value;batch=data.scans.find(s=>s.batch===chosen);choose("finish");refresh(true);
  };
  id("refresh").onclick=()=>refresh(true);
  window.addEventListener("inspect-registration",e=>{
    chosen=e.detail;active="review";signature="";
    desk.setMode("process");
  });
  id("all").onclick=()=>submit("auto");
  let modeSaving=false;
  window.addEventListener("process-settings",e=>{
    id("mode-box").hidden=false;
    if(!modeSaving)id("mode").value=e.detail||"auto";
  });
  id("mode").onchange=async()=>{
    modeSaving=id("mode").disabled=true;
    try{await call("mode",{mode:id("mode").value});id("mode-note").textContent="已保存，对下次新建或续扫的批次生效。"}
    catch(e){id("mode-note").textContent=e.message}
    finally{modeSaving=id("mode").disabled=false}
  };
  window.addEventListener("workspace-change",e=>{
    if(e.detail==="process"){refresh(true)}else{seq++;flight++;signature="";stage.replaceChildren()}
  });
  $("stop").addEventListener("click",()=>{afterSave=state.id});
  window.addEventListener("mapping-state",()=>{
    if(afterSave&&state.id===afterSave&&state.status==="sealed"&&$("drive-end").hidden){
      chosen=state.id;afterSave=false;active="finish";desk.setMode("process");
    }
  });
  window.addEventListener("DOMContentLoaded",()=>{if(location.hash==="#process")desk.setMode("process")});
  setInterval(()=>{if(current()&&!working&&!document.hidden)refresh()},5000);
  const hint=text=>id("hint").textContent=text;
  function empty(text){stage.replaceChildren(node("div",text,"pp-info"))}
  function slider(min,max,value,fn){
    const e=node("input");e.type="range";e.min=min;e.max=max;e.value=value;e.oninput=()=>fn(+e.value);return e;
  }
  async function render(ix){
    const s=batch,url=endpoint(),k=active,e=s.stages?.[k],n=s.frames||0;
    opt.replaceChildren();hint("");empty("正在读取预览…");
    if(k==="input"){
      if(!n)return empty("该批次没有 RGB-D 图像");
      const rgb=node("img"),depth=node("img"),caption=node("b"),pose=link("位姿 JSON","");
      rgb.className=depth.className="pp-split";rgb.alt="彩色原图";depth.alt="深度预览";
      const go=i=>{rgb.src=url+"rgb/"+i;depth.src=url+"depth_preview/"+i;caption.textContent=(i+1)+" / "+n;pose.href=url+"frame/"+i};
      stage.replaceChildren(rgb,depth);opt.append(caption,slider(0,n-1,0,go),pose);go(0);
      const q=s.quality||{};
      hint("回环 "+(s.closures||0)+" 次 · 重叠偏低 "+(q.overlap||0)+" 组 · 转角偏大 "+(q.turn||0)+" 组 · 深度不足 "+(q.depth||0)+" 组。提示可能重复，原件全部保留。");return;
    }
    if(!s.sealed)return empty("请先保存本批地图");
    if(k==="finish"){
      const im=node("img");im.src=url+"raw";im.alt="SLAM 底图";stage.replaceChildren(im);
      opt.append(link("原图 ↗",url+"raw"));hint("自动修整生成独立展示图，保留原始地图和导航数据。");
      if(s.finished){
        const after=node("img");after.src=url+"finished";after.alt="修整图";
        im.className=after.className="pp-split";stage.append(after);
        opt.append(link("修整图 ↗",url+"finished"),node("span","左侧原图 · 右侧修整图"));
      }return;
    }
    if(k==="review")return registration(ix,url,s);
    if((k==="box"||k==="cloud") && s.can_preview && e?.available)
      opt.append(button(k==="box"?"预览拟物体地图":"查看完整点云",()=>
        window.dispatchEvent(new CustomEvent("atlas-view",{detail:{draft:s.batch,view:k==="box"?"map":"three"}}))));
    if(k==="box"){
      opt.append(node("span","建模方式"),pick({adaptive:"自适应关键帧",full:"全帧精细"},strategy,v=>{strategy=v}));
      hint(e?.total?"本轮使用 "+e.total+" / "+n+" 帧。按时间戳回查原图，模型命名完成后展示结果。":"自适应模式跳过相近视角，可能减少小物体观测。点云、漫游和补检均使用全帧。");
    }
    if(k==="sahi"){
      for(const [name,t] of Object.entries(targets)){
        const l=node("label"),c=node("input");c.type="checkbox";c.checked=phrases.includes(name);
        c.onchange=()=>{phrases=phrases.filter(k=>k!==name);if(c.checked)phrases.push(name)};
        l.append(c,t);opt.append(l);
      }
      hint("全帧整图与切片检测，按置信度排序。多帧、有深度的候选经过去重后进入人工审核。");
    }
    if(!e?.available){
      empty(phase(k)[1]+" · "+desc[phase(k)[0]]);
      stage.firstChild.classList.add("pp-progress");return;
    }
    if(k==="walk"){
      opt.append(link("打开漫游 ↗",url+"walk"));hint("拖动环视，W / S 前后移动，A / D 转向。仅控制虚拟视角。");
      const cover=node("img");cover.src=url+"rgb/"+Math.floor(n/2);cover.alt="漫游采集视角";
      stage.replaceChildren(cover,node("span","采集原图 · 点击加载三维漫游","pp-float"));
      opt.append(button("加载三维漫游",()=>{const frame=node("iframe");frame.src=url+"walk";frame.title="本批漫游";stage.replaceChildren(frame)}));return;
    }
    if(k==="cloud"){
      const res=await fetch(url+"quick-cloud");
      if(!res.ok)throw Error("未能加载点云");
      const buf=await res.arrayBuffer();if(ix!==seq)return;
      const points=unpack(buf);
      const actions=Array.from(opt.children);
      cloud(points,ix,e.points);
      if(points.length/6<Math.min(e.points,60000)){
        const full=button("高密度预览",async()=>{
          full.disabled=true;full.textContent="加载中…";
          try{
            const dense=await fetch(url+"cloud");
            if(!dense.ok)throw Error();
            const all=await dense.arrayBuffer();
            if(ix!==seq)return;
            opt.replaceChildren(...actions);cloud(new Float32Array(all),ix,e.points);
          }catch{full.disabled=false;full.textContent="重试高密度预览"}
        });
        opt.append(full);
      }
      return;
    }
    const hits=await call("batch/"+chosen+"/"+(k==="box"?"objects":"sahi"));
    if(ix!==seq)return;
    return items(hits,url,ix,k);
  }

  async function items(hits,url,ix,k){
    if(!hits.length)return empty("处理完成，未检出候选");
    const select=pick(Object.fromEntries(hits.map((h,i)=>[i,(i+1)+" · "+(h.name||h.label)+"  "+(k==="sahi"?Math.round(h.score*100)+"%":h.evidence.length+" 次观测")])),0,()=>show(0));
    let index=0,request=0;
    function show(i){
      const h=hits[+select.value],ev=h.evidence;
      const r=++request;
      if(!ev.length)return empty("此物体没有可核实的原图证据");
      index=(i+ev.length)%ev.length;
      const v=ev[index],p=url+"rgb/"+v.frame;
      open.href=p;
      loadImage(p).then(im=>{
        if(ix!==seq||r!==request)return;
        const canvas=node("canvas");canvas.width=im.width;canvas.height=im.height;
        const ctx=canvas.getContext("2d");ctx.drawImage(im,0,0);
        const [x,y,X,Y]=v.box;ctx.lineWidth=4;ctx.strokeStyle="#ffbd23";ctx.strokeRect(x,y,X-x,Y-y);
        stage.replaceChildren(canvas,node("span","第 "+(v.frame+1)+" 组  ·  证据 "+(index+1)+" / "+ev.length+
          (h.xyz?"  ·  "+h.xyz.map(v=>Number(v).toFixed(2)).join(", ")+" m":" · 无可靠深度"),"pp-float"));
      }).catch(()=>{if(ix===seq&&r===request)empty("读取证据失败")});
    }
    const open=link("原图 ↗","");
    opt.append(select,button("上一张",()=>show(index-1)),button("下一张",()=>show(index+1)),open);show(0);
    if(k!=="box")return;
    const [img,plans]=await Promise.all([loadImage(url+"raw"),call("batch/"+chosen+"/plan")]);
    if(ix!==seq)return;
    opt.append(button("物体分布",()=>{
      request++;
      const c=node("canvas");c.width=img.width*3;c.height=img.height*3;
      const ctx=c.getContext("2d");ctx.drawImage(img,0,0,c.width,c.height);
      const {origin,resolution}=plans.geometry,locs=[];
      hits.forEach(({xyz},i)=>{
        if(!xyz)return;
        const x=3*(xyz[0]-origin[0])/resolution,y=c.height-3*(xyz[1]-origin[1])/resolution;
        locs.push([i,x,y]);ctx.fillStyle=i===+select.value?"#ee831a":"#007c70";ctx.strokeStyle="white";ctx.lineWidth=2;
        ctx.beginPath();ctx.arc(x,y,i===+select.value?10:7,0,7);ctx.fill();ctx.stroke();
      });
      c.onclick=e=>{
        const r=c.getBoundingClientRect(),f=Math.min(r.width/c.width,r.height/c.height);
        const x=(e.clientX-r.left-r.width/2)/f+c.width/2,y=(e.clientY-r.top-r.height/2)/f+c.height/2;
        const d=([,a,b])=>Math.hypot(a-x,b-y);
        const p=locs.sort((a,b)=>d(a)-d(b))[0];if(p&&d(p)<20){select.value=p[0];show(0)}
      };
      stage.replaceChildren(c,node("span","本批局部坐标 · 点击标记查看原图","pp-float"));
    }));
  }
  function unpack(buf){
    if(buf.byteLength<=24||(buf.byteLength-24)%9)throw Error("点云预览不完整");
    const header=new Float32Array(buf,0,6),data=new DataView(buf,24);
    const v=new Float32Array(data.byteLength/9*6);
    for(let i=0,n=0;i<data.byteLength;i+=9,n+=6){
      for(let j=0;j<3;j++){
        v[n+j]=header[j]+data.getUint16(i+2*j,true)*header[j+3];
        v[n+j+3]=data.getUint8(i+6+j);
      }
    }
    return v;
  }
  function cloud(v,ix,total){
    const c=node("canvas"),ctx=c.getContext("2d");
    stage.replaceChildren(c);let yaw=0,pitch=.38,zoom=1;
    const low=[Infinity,Infinity,Infinity],hi=low.map(x=>-x);
    for(let i=0;i<v.length;i+=6)for(let j=0;j<3;j++){low[j]=Math.min(low[j],v[i+j]);hi[j]=Math.max(hi[j],v[i+j])}
    const ctr=low.map((x,j)=>(x+hi[j])/2),size=v.length<120000?3:2;
    function paint(){
      if(ix!==seq)return;
      c.width=Math.max(c.clientWidth,1);c.height=Math.max(c.clientHeight,1);
      const a=Math.cos(yaw),b=Math.sin(yaw),p=Math.cos(pitch),q=Math.sin(pitch);
      const k=.85*zoom*Math.min(c.width,c.height)/Math.max(...hi.map((x,j)=>x-low[j]),.1);
      for(let i=0;i<v.length;i+=6){
        const x=v[i]-ctr[0],y=v[i+1]-ctr[1],z=v[i+2]-ctr[2];
        ctx.fillStyle="rgb("+v[i+3]+","+v[i+4]+","+v[i+5]+")";
        ctx.fillRect(c.width/2+k*(a*x-b*y),c.height/2-k*(p*(b*x+a*y)+q*z),size,size);
      }
    }
    c.onpointerdown=e=>c.setPointerCapture(e.pointerId);
    c.onpointermove=e=>{if(c.hasPointerCapture(e.pointerId)){yaw+=e.movementX*.008;pitch+=e.movementY*.008;paint()}};
    c.onwheel=e=>{e.preventDefault();zoom=Math.min(8,Math.max(.4,zoom*Math.exp(-e.deltaY*.001)));paint()};
    opt.append(button("重置视角",()=>{yaw=0;pitch=.38;zoom=1;paint()}));
    hint("拖动旋转 · 滚轮缩放 · 预览 "+(v.length/6).toLocaleString()+" / "+total.toLocaleString()+" 点，原始分块保留全量点云。");paint();
  }
  async function registration(ix,url,s){
    if(s.included){empty("已收录到 "+data.current);opt.append(button("查看正式地图",()=>desk.setMode("indoor")));return}
    if(!s.registration)return empty("等待归档与轨迹配准");
    const d="batch/"+chosen+"/";
    const [stats,plan,im,base]=await Promise.all([call(d+"alignment"),call(d+"plan"),loadImage(url+"raw"),loadImage(api+data.current+"/raw.png")]);
    if(ix!==seq)return;
    const {fit,raw}=stats,g=plan.geometry,b=plan.base;
    const c=node("canvas"),ctx=c.getContext("2d");c.width=im.width*3;c.height=im.height*3;
    const stencil=node("canvas");stencil.width=im.width;stencil.height=im.height;
    const pen=stencil.getContext("2d");pen.drawImage(im,0,0);
    const pixels=pen.getImageData(0,0,im.width,im.height);
    for(let i=0;i<pixels.data.length;i+=4)pixels.data.set([0,155,138,pixels.data[i]<60?255:0],i);
    pen.putImageData(pixels,0,0);
    let refined=!!fit.transform,alpha=.9;
    function plot(){
      const t=refined?fit.transform:raw.transform;
      ctx.save();ctx.fillStyle="#eee";ctx.fillRect(0,0,c.width,c.height);
      ctx.translate(-3*g.origin[0]/g.resolution,c.height+3*g.origin[1]/g.resolution);
      ctx.scale(3/g.resolution,-3/g.resolution);
      ctx.rotate(-Math.atan2(t[1][0],t[0][0]));
      ctx.translate(b.origin_x-t[0][3],b.origin_y-t[1][3]+base.height*b.resolution);
      ctx.scale(b.resolution,-b.resolution);ctx.drawImage(base,0,0);ctx.restore();
      ctx.globalAlpha=alpha;ctx.drawImage(stencil,0,0,c.width,c.height);ctx.globalAlpha=1;
    }
    stage.replaceChildren(c,node("span","黑色为基线 · 青绿为新扫描","pp-float"));plot();
    opt.append(pick(fit.transform?{fit:"墙线精配准",raw:"原始配准"}:{raw:"原始配准"},null,v=>{refined=v==="fit";plot()}),slider(0,100,90,v=>{alpha=v/100;plot()}));
    hint("原轨迹 P95 "+raw.error+" m / "+raw.yaw_error+"° · "+(fit.error||(
      "稳定帧 "+fit.stable+"/"+fit.total+" · 验证墙线 15 cm 内 "+fit.before+"% → "+fit.after+"% · 共同区域 "+
      fit.shared+"/"+fit.held+" 点，匹配 "+fit.shared_before+"% → "+fit.shared_after+"%，中位距离 "+
      fit.median_before_cm+" → "+fit.median_cm+" cm。"+(fit.qualified?"请核对墙角和门洞。":"请改用手动地标。"))));
    if(!canReview()){opt.append(node("span","等待拟物体和点云取回后审核"));return}
    const review=overlay=>window.dispatchEvent(new CustomEvent("process-review",{detail:{batch:s.batch,base:stats.base,overlay}}));
    opt.append(button("手动地标与审核",()=>review(null)));
    if(fit.qualified)opt.append(button("核对精配准",()=>{
      if(!refined)return message("请先切回墙线精配准预览",true);
      if(confirm("请核实墙线、墙角与门洞重合。仅生成候选，仍需逐项审核，是否继续？"))review(fit.transform);
    }));
  }
})();
