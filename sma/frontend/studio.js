const api = "/api/v1";
const $ = (id) => document.getElementById(id);
const groups = {upper:"上肢",lower:"下肢",torso:"躯干",trajectory:"轨迹",smoothness:"连贯性"};
const squatGroups = {knee:"膝屈曲",hip:"髋屈曲",trunk:"躯干倾角"};
let liveId=null;
let liveGeneration=0;
let liveExercise="taichi";
const livePath=()=>"/live/"+liveExercise;
const views = {front:"正面", side:"侧面", back:"背面"};
const sides = {left:"左式",right:"右式",neutral:"无左右区分"};
const states = {published:"已发布", ready:"可作参考", rejected:"未检测到骨架", disabled:"已停用", processing:"预处理中",
  running:"处理中",queued:"排队中",failed:"失败",cancelled:"已取消",completed:"已完成"};
const sec = t => (t/1000).toFixed(2);
const clockTime = ms => {
  const seconds=Math.floor(Math.max(0,ms)/1000);
  return Math.floor(seconds/60)+":"+String(seconds%60).padStart(2,"0");
};
let refs = [], selected, mode, updating, review, timer, hasSkeleton;
const automatic = {reference_id: "auto"};
let canRecognize = false;
let streamUpload = false, uploadRequest = null;
let referenceSnapshot, taskSnapshot;
let pendingExport = null;
function node(tag, label, className) {
  const e=document.createElement(tag);
  if(label != null) e.textContent=label;
  if(className) e.className=className;
  return e;
}
function clickButton(label, action){
  const e=node("button",label);
  e.onclick=guard(action);
  return e;
}
function guard(action){
  return async (...args)=>{try {await action(...args)} catch(err){$("notice").textContent=err.message}};
}
async function request(path,method="GET",body){
  const res=await fetch(api+path,{method,body});
  const data=await res.json();
  if(!res.ok) throw new Error(typeof data.detail==="string"?data.detail:JSON.stringify(data.detail));
  return data;
}
function tab(name){
  if(name!=="live" && liveId) guard(stopLive)();
  for(const id of ["assess","library","live","tasks"]) if($(id)) $(id).hidden=id!==name;
  for(const b of document.querySelectorAll("#studio nav button")) {
    if(b.dataset.tab===name) b.setAttribute("aria-current","page"); else b.removeAttribute("aria-current");
  }
}
function setPracticeVideo(url,startMs=0){
  const video=$("practice-video");
  video.pause();
  video.onloadedmetadata=url?()=>{video.currentTime=startMs/1000}:null;
  if(url) video.src=playbackUrl(video,url); else {video.removeAttribute("src");video.load()}
  video.hidden=!url; $("practice-empty").hidden=!!url;
}
function seekPractice(ms){
  const video=$("practice-video");
  const seek=()=>{video.currentTime=Math.max(0,ms)/1000};
  if(video.readyState>=1) seek();
  else video.onloadedmetadata=seek;
  if(video.getBoundingClientRect().bottom<=0) video.scrollIntoView({block:"center"});
}
function playbackUrl(video,path){
  const url=new URL(path,location.origin);
  if(!video.canPlayType('video/mp4; codecs="avc1.42E01E"'))url.searchParams.set("playback","webm");
  return url.toString();
}
function bars(scores={}, labels=groups){
  const rows=[];
  for(const [k,label] of Object.entries(labels)){
    const row=node("div",null,"metric"), meter=node("meter");
    meter.min=0;meter.max=100;meter.value=scores[k]??0;meter.setAttribute("aria-hidden","true");
    if(scores[k]==null) row.classList.add("unscored");
    row.append(node("span",label),meter,node("b",scores[k]??"—"));rows.push(row);
  }
  $("bars").replaceChildren(...rows);
}
const usable=r=>r.status==="published" || (hasSkeleton && r.status==="ready");
const skeletonUrl=tid=>api+"/tasks/"+tid+"/skeleton";
const skeletonCaption="全片骨架 · 青色为检测，橙色为估计，侧脸箭头表示鼻尖朝向";
function pick(){
  pendingExport = null;
  selected=$("reference-choice").value==="auto"?automatic:refs.find(r=>r.reference_id+"/"+r.version===$("reference-choice").value && usable(r));
  $("assess").classList.remove("has-report");
  $("assess").querySelector("h1").textContent="视频动作评估";
  $("assess").querySelector(".heading p").textContent=selected===automatic
    ?"上传单人练习视频，系统将按连续动作匹配示范，标出招式和可评片段。"
    :"选择参考模板，上传相同招式、视角和方向的练习视频。";
  $("recognition").hidden=true;
  $("practice-empty").lastElementChild.textContent=selected===automatic?"整套或单式均可，请保持机位固定":"选择参考模板后即可上传";
  $("practice-video").ontimeupdate=null;
  $("score-title").textContent="参考匹配分";$("score-components").textContent="";
  setPracticeVideo(null);$("practice-caption").textContent="骨骼标注";bars();$("score").textContent="—";$("quality").textContent="等待评估结果";
  $("practice-legend").textContent="";
  $("new-assessment").textContent=selected?"上传练习视频":"导入参考视频";
  $("download").hidden=true;$("timeline").replaceChildren();$("timeline").nextElementSibling.hidden=true;
  if($("practice-in-chat")) $("practice-in-chat").hidden=true;
  $("events").replaceChildren(node("p","完成练习评估后，这里会显示可回看的动作区间。","review-empty"));
}
const interval=s=>sec(s[0])+"–"+sec(s[1])+" s";
function itemTitle(title,status){
  const line=node("div",null,"item-title"), badge=node("span",states[status]||status,"state-label");
  badge.dataset.status=status;
  line.append(node("strong",title),badge);
  return line;
}
function description(r){
  const bounds=r.quality.action_segment;
  const range=bounds===null?"未定位到动作片段":interval(bounds||[r.metadata.start_ms,r.metadata.end_ms]);
  const chapters=r.metadata.chapter_source==="video_titles"?" · "+r.metadata.phase_names.length+" 式字幕分段":"";
  return views[r.metadata.view]+" · "+sides[r.metadata.side]+" · "+range+chapters;
}
function openVideo(title,caption,path,forReview=false){
  const dialog=$("review"),video=$("review-video"),check=$("review-check"),info=$("review-info");
  dialog.querySelector("h2").textContent=title;
  check.checked=false;
  check.closest("label").hidden=!forReview;
  $("publish").hidden=!forReview;
  info.textContent=caption+" · 正在加载视频…";
  video.onloadeddata=()=>{info.textContent=caption};
  const url=new URL(playbackUrl(video,path));
  video.onerror=()=>{
    if(!url.searchParams.has("playback")){
      url.searchParams.set("playback","webm");
      video.src=url.href;
    }else{
      info.textContent="视频加载失败，请关闭后重新打开。";
    }
  };
  video.src=url.href;
  dialog.showModal();
}
function openReference(r,forReview=false){
  review=forReview?r:null;
  const hasClip=r.quality.action_segment || (r.quality.action_segment===undefined && ["ready","published","disabled"].includes(r.status));
  let caption=hasClip?description(r):"完整原视频";
  if(forReview){
    caption+=" · 关节覆盖率 "+Math.round(r.quality.valid_coverage*100)+"%";
    if(r.metadata.phase_ms.length) caption+=" · 阶段 "+r.metadata.phase_ms.map(sec).join(", ");
  }
  openVideo((forReview?"审核参考片段 · ":"查看视频 · ")+r.metadata.action_id+" · v"+r.version,
    caption,api+"/references/"+r.reference_id+"/media?version="+r.version,forReview);
}
function openSkeleton(taskId,title){
  if(!hasSkeleton)throw new Error("请在运行服务的终端按 Ctrl+C，再运行 python app.py，刷新后即可查看人物骨架。");
  review=null;
  openVideo(title,skeletonCaption+" · 首次打开需生成标注",skeletonUrl(taskId));
}
async function loadRefs(initial=false){
  const latest=await request("/references?all_versions=true"), snapshot=JSON.stringify(latest);
  if(!initial && snapshot===referenceSnapshot) return;
  refs=latest;referenceSnapshot=snapshot;
  const choice=$("reference-choice"),old=choice.value,valid=refs.filter(usable);
  const openReport=$("assess").classList.contains("has-report");
  const oldLabel=choice.selectedOptions[0]?.textContent;
  const live=$("live-reference");
  if(live){
    const oldLive=live.value, tai=liveExercise==="taichi";
    live.replaceChildren(new Option(tai?"仅查看骨架":"仅识别阶段和计次",""));
    for(const r of valid.filter(r=>tai?r.taichi:r.quality.squat_template)) live.add(new Option(r.metadata.action_id+" · v"+r.version,r.reference_id+"/"+r.version));
    if([...live.options].some(o=>o.value===oldLive)) live.value=oldLive;
  }
  choice.replaceChildren();
  if(canRecognize && valid.some(r=>r.taichi&&!r.quality?.scoring_reason)) {
    choice.add(new Option("自动识别太极招式并匹配示范","auto"));
  }
  for(const r of valid) choice.add(new Option(r.metadata.action_id+" · v"+r.version,r.reference_id+"/"+r.version));
  if(!valid.length) choice.add(new Option("暂无可用参考模板",""));
  if([...choice.options].some(o=>o.value===old)) choice.value=old;
  else if(openReport && old){choice.add(new Option(oldLabel,old));choice.value=old}
  if(initial || old!==choice.value) pick();
  else if(openReport){
    selected=old==="auto"?automatic:valid.find(r=>r.reference_id+"/"+r.version===old);
    $("new-assessment").textContent=selected?"上传练习视频":"导入参考视频";
  }
  const list=$("references");
  list.replaceChildren();
  if(!refs.length) list.append(node("div","尚无参考模板。请导入参考视频。","empty"));
  for(const r of refs){
    const item=node("div",null,"item"),left=node("div"),actions=node("div",null,"actions");
    const label=!hasSkeleton && r.status==="rejected"?"待复核":states[r.status];
    left.append(itemTitle(r.metadata.action_id+" · v"+r.version,label==="待复核"?label:r.status),node("small",description(r)+" · "+(r.quality.reason||r.metadata.source)));
    if(r.quality.squat_count!=null) left.append(node("small","侧面深蹲 · 已识别 "+r.quality.squat_count+" 次完整动作"+(r.quality.scoring_reason?" · "+r.quality.scoring_reason:"")));
    actions.append(clickButton("查看视频",()=>openReference(r)));
    actions.append(clickButton("查看骨架",()=>openSkeleton(r.task_id,r.metadata.action_id+" · v"+r.version+" · 人物骨架")));
    if(["ready","disabled"].includes(r.status)) actions.append(clickButton("审核发布",()=>openReference(r,true)));
    if(usable(r)) actions.append(clickButton("停用",async()=>{
      await request("/references/"+r.reference_id+"/disable?version="+r.version,"POST");await loadRefs();
    }));
    actions.append(clickButton("新建版本",()=>openForm("reference",r)));
    item.append(left,actions);list.append(item);
  }
}
function openForm(kind,prior=null){
  if(kind==="assessment"&&!selected) throw new Error("请先导入能检测到人物骨架的参考视频。");
  const f=$("upload-form");f.reset();mode=kind;updating=prior;
  const auto=mode==="assessment"&&selected===automatic;
  const r=prior || (mode==="assessment"&&!auto?selected:null);
  for(const key of ["action_id","exercise","motion_profile","view","side","source"]){
    const field=f.elements[key];
    if(!field)continue;
    field.closest(key==="view"||key==="side"?".two":"label").hidden=auto;
    field.disabled=auto;
  }
  $("auto-hint").hidden=!auto;
  if(r){for(const k of ["action_id","view","side"]) f.elements[k].value=r.metadata[k]}
  if(f.elements.exercise){
    f.elements.exercise.value=r?(r.metadata.exercise||"auto"):f.elements.exercise.options[0].value;
    f.elements.exercise.disabled=mode==="assessment";
  }
  if(f.elements.motion_profile){
    f.elements.motion_profile.value=r?.metadata.overrides?.motion_profile||r?.quality?.motion_profile||"skeleton";
    f.elements.motion_profile.disabled=mode==="assessment" || f.elements.exercise.value==="squat";
  }
  $("phase-field").hidden=mode!=="reference";
  const phaseNamesField=$("phase-names-field");
  if(phaseNamesField) phaseNamesField.hidden=mode!=="reference";
  if(prior){
    f.elements.phases.value=(prior.metadata.phase_ms||[]).map(ms=>ms/1000).join(", ");
    if(f.elements.phase_names) f.elements.phase_names.value=(prior.metadata.phase_names||[]).join("，");
  }
  $("upload-title").textContent=mode==="reference"?"导入参考视频":auto?"自动识别招式与评分":"上传练习视频";
  $("upload-progress").hidden=true;
  $("form-error").textContent="";$("upload").showModal();
}

function sendVideo(kind, file, metadata, params) {
  const xhr = new XMLHttpRequest();
  const meter = $("upload-meter"), label = $("upload-state"), close = $("close-upload");
  $("upload-progress").hidden = false;
  meter.max = file.size || 1;
  meter.value = 0;
  label.textContent = "正在连接…";
  close.textContent = "取消上传";
  close.setAttribute("aria-label", "取消上传");
  return new Promise((resolve, reject) => {
    let body;
    if (kind==="recognize") {
      xhr.open("POST", api + "/taichi/recognize");
      body = new FormData();
      body.append("file", file);
      body.append("start_ms", metadata.start_ms);
      if(metadata.end_ms!=null)body.append("end_ms", metadata.end_ms);
    } else if (streamUpload) {
      const query = params.toString();
      xhr.open("POST", api + "/uploads/" + kind + (query ? "?" + query : ""));
      xhr.setRequestHeader("Content-Type", "application/octet-stream");
      // JSON escapes also preserve surrogate pairs through ASCII-only HTTP headers.
      xhr.setRequestHeader("X-Clip-Metadata", JSON.stringify(metadata).replace(/[^\x20-\x7e]/g,
        c => "\\u" + c.charCodeAt(0).toString(16).padStart(4, "0")));
      body = file;
    } else {
      xhr.open("POST", api + (kind === "reference" ? "/references" : "/assessments"));
      body = new FormData();
      body.append("file", file);
      body.append("metadata", JSON.stringify(metadata));
      for (const [key, value] of params) body.append(key, value);
    }
    xhr.responseType = "json";
    xhr.upload.onprogress = e => {
      if (!e.lengthComputable || !e.total) return;
      meter.value = Math.round(file.size * e.loaded / e.total);
      label.textContent = "正在上传 " + Math.floor(e.loaded / e.total * 100) + "% · "
        + (meter.value / 1e6).toFixed(1) + " / " + (file.size / 1e6).toFixed(1) + " MB";
    };
    xhr.upload.onload = () => {
      meter.removeAttribute("value");
      label.textContent = "文件已发送，正在校验视频并提交任务…";
      close.disabled = true;
    };
    xhr.onload = () => {
      const detail = xhr.response?.detail;
      if (xhr.status === 202 && xhr.response?.task_id) resolve(xhr.response);
      else reject(new Error(typeof detail === "string" ? detail : "提交失败（HTTP " + xhr.status + "）"));
    };
    xhr.onerror = () => reject(new Error("上传连接中断，请重新提交。"));
    xhr.onabort = () => reject(new Error("上传已取消。"));
    uploadRequest = xhr;
    xhr.send(body);
  }).finally(() => {
    uploadRequest = null;
    close.disabled = false;
    close.textContent = "×";
    close.setAttribute("aria-label", "关闭");
    $("upload-progress").hidden = true;
  });
}
async function history(){
  const list=$("history"),rows=await request("/tasks"),snapshot=JSON.stringify(rows);
  if(snapshot===taskSnapshot) return rows;
  taskSnapshot=snapshot;list.replaceChildren();
  if(!rows.length) list.append(node("div","还没有处理记录。","empty"));
  for(const r of rows){
    const item=node("div",null,"item"),left=node("div"),actions=node("div",null,"actions");
    left.append(itemTitle(r.kind==="reference"?"参考预处理":"练习评估",r.status),
      node("small",new Date(r.created*1000).toLocaleString()+" · "+(r.reason||r.error||r.export_error||r.quality?.reason||r.stage)+(r.status==="running"?" "+Math.round(r.progress*100)+"%":"")));
    if(r.assessment_id) actions.append(clickButton("查看报告",()=>showReport(r.assessment_id)));
    actions.append(clickButton("查看骨架",()=>openSkeleton(r.task_id,"人物骨架")));
    if(["running","queued"].includes(r.status))actions.append(clickButton("取消",async()=>{await request("/tasks/"+r.task_id+"/cancel","POST");await history()}));
    if(["failed","cancelled"].includes(r.status)||r.export_error)actions.append(clickButton("重试",async()=>{await request("/tasks/"+r.task_id+"/retry","POST");await history()}));
    if(!["running","queued"].includes(r.status))actions.append(clickButton("删除",async()=>{
      if(confirm("删除该任务、视频及其专属派生数据？")){await request("/tasks/"+r.task_id,"DELETE");await history();await loadRefs()}
    }));
    item.append(left,actions);list.append(item);
  }
  return rows;
}
function reportRecognition(r){
  const card=$("recognition"), info=r.recognition, visual=r.visual_motion;
  card.replaceChildren();
  card.hidden=!info&&!visual;
  if(card.hidden)return;
  if(info?.method==="skeleton_sequence"){
    const heading=node("div",null,"section-head");
    heading.append(node("h2","招式识别"),node("small","识别覆盖 "+Math.round(info.coverage*100)+"%"));
    card.append(heading);
    if(!info.labelled){
      card.append(node("p","已匹配示范，但示范缺少招式标记。为示范添加分界点和招式名后可逐式识别。"));
    }else{
      card.append(node("small","点击时间回看练习。置信度表示连续动作的匹配强度，与动作得分分开计算。"));
      const rows=node("div",null,"form-intervals");
      for(const s of info.segments){
        const title=s.phase==null?s.name+" · 式序待定":s.phase+" · "+s.name;
        const row=clickButton("",()=>seekPractice(s.start_ms));
        row.append(node("span",clockTime(s.start_ms)+" – "+clockTime(s.end_ms)),node("strong",title),
          node("small","置信度 "+Math.round(s.confidence*100)+"%"));
        if(s.candidate_phases)row.title="可能对应第 "+s.candidate_phases.join("、")+" 段，请补录相邻动作";
        rows.append(row);
      }
      card.append(rows);
    }
  }
  if(visual){
    const group=node("div",null,"visual-motion");
    group.append(node("h2",visual.score==null?"画面运动检查":"画面运动辅助分 · "+visual.score+" / 100"));
    if(visual.score!=null){
      group.append(node("p","方向与分布 "+visual.trajectory_score+" 分 · 节奏 "+visual.rhythm_score+" 分 · 运动覆盖 "+Math.round(visual.coverage*100)+"%"),
        clickButton("回看练习 "+interval([visual.start_ms,visual.end_ms]),()=>seekPractice(visual.start_ms)));
    }
    group.append(node("small",visual.reason||visual.limitation));
    card.append(group);
  }
}
function reportScore(r){
  const info=r.taichi, whole=r.score!=null;
  const partial=!whole && info?.assessed_segments?.score!=null ? info.assessed_segments : null;
  const score=partial?.score??r.score;
  const channels={geometry:"姿态几何",trajectory:"运动轨迹",flow:"光流运动",rhythm:"节奏连贯"};
  bars(r.subscores||{},r.motion?channels:r.squat?squatGroups:groups);
  $("assess").classList.add("has-report");
  $("score-title").textContent=r.motion?"多通道试评 v1":partial?"可评片段综合分":info && whole?"整段太极综合分":"参考匹配分";
  $("score").textContent=score==null?"—":score.toFixed(1);
  const components=$("score-components");
  components.replaceChildren();
  if(r.motion){
    const status={SCORED:"已评分",PARTIAL:"部分可评",INSUFFICIENT_DATA:"证据不足",INCOMPARABLE:"不可比"};
    components.append(node("span",status[r.assessment_status]||r.assessment_status));
    for(const [k,w] of Object.entries(r.motion.weights)) components.append(node("span",channels[k]+" "+Math.round(w*100)+"%"));
    const measured=r.motion.skeleton_segments;
    if(!whole && measured?.score!=null) components.append(node("span","骨架与阶段单独评估 "+measured.score+" 分 · 覆盖 "+Math.round(measured.coverage*100)+"%"));
  }
  if(info && score!=null){
    const skeleton=partial?partial.skeleton_score:info.whole_skeleton_score;
    const phase=partial?partial.phase_score:info.whole_phase_score;
    for(const [name,value,weight] of [["骨架",skeleton,info.weights.skeleton],["阶段匹配",phase,info.weights.phase]]){
      components.append(node("span",name+" "+(value??"—")+" × "+Math.round(weight*100)+"%"));
    }
  }else if(info?.whole_skeleton_score!=null){
    components.textContent="原骨架整段评分 "+info.whole_skeleton_score+" 分 · 阶段证据不足";
  }
  const quality=$("quality");
  quality.replaceChildren();
  const measures=Object.entries(r.motion?.coverage||{}).map(([k,v])=>[channels[k]+"有效覆盖",v]);
  for(const [label,fraction] of [["骨架关节有效覆盖",r.quality?.valid_coverage],["练习帧匹配率",info?.matched_coverage],["参考动作覆盖",info?.reference_coverage??r.motion?.reference_coverage],["纳入片段评分",partial?.coverage],...measures]){
    if(!Number.isFinite(fraction)) continue;
    const line=node("span",null,"quality-measure");
    line.append(node("span",label),node("b",(fraction*100).toFixed(1)+"%"));
    quality.append(line);
  }
  if(r.reason) quality.append(node("span",r.reason,"quality-reason"));
}
function eventGroup(event){
  if(event.body_part==="flow") return "flow";
  const prefix=event.metric?.split("_")[0];
  if(Object.hasOwn(groups,prefix)) return prefix;
  if(Object.hasOwn(groups,event.body_part)) return event.body_part;
  if(/_(shoulder|elbow|wrist)$/.test(event.body_part)) return "upper";
  if(/_(hip|knee|ankle|toe)$/.test(event.body_part)) return "lower";
  return "other";
}
// Older reports include directions for the former two-video layout.
const eventFeedback=event=>event.feedback?.replace("，请对照两段视频的标记帧。","。");
function timelineLane(label,items,duration,onSelect,isTracking=false){
  const lane=node("div",null,"timeline-lane"), track=node("div",null,"timeline-track");
  for(const item of items){
    const mark=clickButton("",()=>onSelect(item));
    mark.className=isTracking?"track-gap":"deviation-mark";
    mark.title=interval([item.start_ms,item.end_ms])+" · "+(eventFeedback(item)||item.reason||label);
    // The equivalent list below provides full-size, keyboard-operable targets.
    mark.tabIndex=-1;mark.setAttribute("aria-label",mark.title);
    const start=Math.min(100,Math.max(0,100*item.start_ms/duration));
    mark.style.left=start+"%";
    mark.style.width=Math.min(100-start,Math.max(0,100*(item.end_ms-item.start_ms)/duration))+"%";
    track.append(mark);
  }
  lane.append(node("span",label),track);return lane;
}
function reportTimeline(r){
  const timeline=$("timeline"), list=$("events"), axis=timeline.nextElementSibling;
  timeline.replaceChildren();list.replaceChildren();
  axis.hidden=false;
  const end=$("duration");end.textContent=clockTime(r.duration_ms);
  axis.replaceChildren(...[0,.25,.5,.75].map(fraction=>node("span",clockTime(fraction*r.duration_ms))),end);
  const duration=Math.max(1,r.duration_ms);
  const video=$("practice-video");
  const updateCursor=()=>timeline.style.setProperty("--playhead",Math.min(100,100*video.currentTime*1000/duration)+"%");
  video.ontimeupdate=updateCursor;updateCursor();
  const info=r.taichi;
  if(r.squat){
    const reps=r.squat.repetitions.map((rep,i)=>({...rep,feedback:"第 "+(i+1)+" 次深蹲",end_ms:rep.start_ms+rep.duration_ms}));
    if(reps.length) timeline.append(timelineLane("完整深蹲",reps,duration,rep=>seekPractice(rep.start_ms)));
    list.append(node("h3","完整深蹲 "+r.squat.count+" 次"));
    for(const rep of reps){
      const row=clickButton(rep.feedback+" · "+rep.score+" 分 · "+sec(rep.duration_ms)+" s（参考时长的 "+rep.tempo_ratio+" 倍）",()=>seekPractice(rep.bottom_ms));
      row.append(node("small","底部 "+sec(rep.bottom_ms)+" s · "+(rep.deviation||"未见持续偏差")));
      list.append(row);
    }
    for(const part of r.squat.incomplete) list.append(node("small",interval([part.start_ms,part.end_ms])+" · 未计次 · "+part.reason));
    return;
  }
  const events=r.events||[], gaps=info?.interruptions||r.motion?.interruptions||[];
  const labels={...groups,flow:"光流运动",other:"其他"};
  const byGroup=new Map();
  for(const event of events){
    const key=eventGroup(event);
    if(!byGroup.has(key)) byGroup.set(key,[]);
    byGroup.get(key).push(event);
  }
  const tools=node("div",null,"event-tools"), title=node("h3"), filter=node("select");
  filter.setAttribute("aria-label","筛选偏差维度");
  filter.add(new Option("全部维度",""));
  for(const [key,label] of Object.entries(labels)) if(byGroup.has(key)) filter.add(new Option(label+"（"+byGroup.get(key).length+"）",key));
  filter.hidden=byGroup.size<=1;
  tools.append(title,filter);
  const rows=node("div",null,"event-rows"), pager=node("div",null,"event-pager"), pageLabel=node("span");
  const size=6;
  let page=0, displayed=events, active;
  const previous=clickButton("上一页",()=>{page--;renderPage();if(previous.disabled) next.focus()});
  const next=clickButton("下一页",()=>{page++;renderPage();if(next.disabled) previous.focus()});
  pageLabel.setAttribute("role","status");pager.append(previous,pageLabel,next);
  function activate(event,fromMark){
    active=event;
    if(fromMark){
      page=Math.floor(displayed.indexOf(event)/size);
      renderPage();
    }else for(const row of rows.children) row.classList.toggle("selected",row.eventRecord===event);
    seekPractice(event.key_ms);
  }
  function renderPage(){
    rows.replaceChildren();
    const count=displayed.length, pages=Math.ceil(count/size);
    title.textContent="偏差记录 · "+count+" 条";
    for(const event of displayed.slice(page*size,(page+1)*size)){
      const row=clickButton("",()=>activate(event,false));
      row.className="event-row";row.eventRecord=event;
      row.classList.toggle("selected",active===event);
      const body=node("span",null,"event-body");
      body.append(node("strong",eventFeedback(event)),node("small","观测 "+event.observed+" / 参考 "+event.reference+" "+event.unit+" · 参考帧 "+event.reference_frame+" · 置信度 "+event.confidence));
      row.append(node("span",interval([event.start_ms,event.end_ms]),"event-time"),body,node("span","回看","jump"));
      rows.append(row);
    }
    previous.disabled=page===0;next.disabled=page+1>=pages;
    pageLabel.textContent=(page+1)+" / "+pages+" 页";pager.hidden=pages<=1;
  }
  function renderTracks(){
    timeline.replaceChildren();
    for(const [key,name] of Object.entries(labels)){
      if(!byGroup.has(key) || (filter.value && filter.value!==key)) continue;
      timeline.append(timelineLane(name,byGroup.get(key),duration,event=>activate(event,true)));
    }
    if(gaps.length) timeline.append(timelineLane("骨架观测",gaps,duration,gap=>seekPractice(gap.start_ms),true));
  }
  filter.onchange=()=>{displayed=byGroup.get(filter.value)||events;page=0;renderPage();renderTracks()};
  renderTracks();axis.hidden=!timeline.childElementCount;
  if(events.length){
    list.append(tools,rows,pager);renderPage();
  }else list.append(node("p",r.reason||"此片段没有达到阈值的持续偏差。","review-empty"));
  function details(label,items,makeRow){
    if(!items?.length) return;
    const block=node("details");block.append(node("summary",label+" · "+items.length));
    for(const item of items) block.append(makeRow(item));
    list.append(block);
  }
  if(r.motion){
    details("阶段时长对照",r.motion.phases,p=>clickButton("第 "+p.index+" 段 · 练习 "+interval([p.start_ms,p.end_ms])+" · 相对参考时长占比 "+p.relative_duration_ratio+" 倍",()=>seekPractice(p.start_ms)));
    details("骨架观测提示",gaps,gap=>clickButton(interval([gap.start_ms,gap.end_ms])+" · "+gap.reason,()=>seekPractice(gap.start_ms)));
  }
  const phases=info?.phases||r.motion?.taichi_phases;
  if(!phases) return;
  const checkStatus={insufficient_visibility:"关节可见度不足",reference_visibility:"参考关节可见度不足",
    no_reference_transition:"参考中缺少可测的转换",partial_phase:"只观察到部分阶段",missing_transition:"未观察到对应转换"};
  details((info?.phase_source??r.motion?.phase_source)==="marked"?"标记阶段":"参考进度分段",phases,p=>{
    const section=node("div"), title="第 "+p.index+" 段"+(p.name?" · "+p.name:"");
    const coverage=Number.isFinite(p.reference_coverage)?" · 参考覆盖 "+Math.round(p.reference_coverage*100)+"%":"";
    const label=title+" · 参考 "+interval([p.reference_start_ms,p.reference_end_ms])+coverage+" · "+
      (p.score==null?(p.phase_score!=null?"阶段匹配 "+p.phase_score+" 分 · 骨架证据不足，综合分留空":"可比证据不足"):(p.complete===false?"片段 ":"")+p.score+" 分（骨架 "+p.skeleton_score+"，阶段匹配 "+p.phase_score+"）");
    section.append(p.start_ms==null?node("p",label):clickButton(label+" · 练习 "+interval([p.start_ms,p.end_ms]),()=>seekPractice(p.start_ms)));
    if(p.intervals_ms?.length>1){
      const spans=node("details");spans.append(node("summary","可比练习区间"));
      for(const span of p.intervals_ms) spans.append(clickButton(interval(span),()=>seekPractice(span[0])));
      section.append(spans);
    }
    for(const c of p.checks||[]){
      const value=c.score==null?"":c.score+" 分";
      const text=c.label+" · "+[value,checkStatus[c.status]].filter(Boolean).join(" · ");
      const range=c.interval_ms??c.review_interval_ms;
      if(range) section.append(clickButton(text+" · 最大持续差异 "+interval(range),()=>seekPractice(range[0])));
      else section.append(node("p",text+(c.lag_ms==null?"":" · 手部相对脚步时间差 "+c.lag_ms+" 毫秒（参考 "+c.reference_lag_ms+" 毫秒）")));
    }
    return section;
  });
  if(!info) return;
  details("骨架观测提示",gaps,gap=>clickButton(interval([gap.start_ms,gap.end_ms])+" · "+gap.reason,()=>seekPractice(gap.start_ms)));
  details("原骨架评分的偏差记录",info.whole_skeleton_events,e=>clickButton(interval([e.start_ms,e.end_ms])+" · "+eventFeedback(e),()=>seekPractice(e.key_ms)));
}
async function showReport(id){
  const path="/assessments/"+encodeURIComponent(id);
  const [r,m]=await Promise.all([request(path),request(path+"/media")]);
  tab("assess");$("notice").textContent="";
  const value=r.reference_id+"/"+r.reference_version;
  if(![...$("reference-choice").options].some(o=>o.value===value)) $("reference-choice").add(new Option("历史参考 · v"+r.reference_version,value));
  const reference=refs.find(t=>t.reference_id+"/"+t.version===value);
  $("assess").querySelector("h1").textContent="动作评估报告";
  $("assess").querySelector(".heading p").textContent=[reference?.metadata.action_id,"参考 v"+r.reference_version,"练习时长 "+clockTime(r.duration_ms)].filter(Boolean).join(" · ");
  const auto=r.recognition && [...$("reference-choice").options].some(o=>o.value==="auto");
  $("reference-choice").value=auto?"auto":value;selected=auto?automatic:reference && usable(reference)?reference:null;
  $("new-assessment").textContent=selected?"上传练习视频":"导入参考视频";
  setPracticeVideo(m.annotated||m.original,r.practice_segment?.[0]||0);
  $("practice-caption").textContent=(m.annotated?"骨骼标注":"原视频")+(r.practice_segment?" · "+interval(r.practice_segment):"");
  const legend=$("practice-legend");
  if(m.annotated){
    legend.textContent=r.annotation_mode==="original_skeleton"?"原骨架回放 · 阶段偏差可在时间轴中查看。":"灰白色为观测骨骼，偏差关节按图例高亮。";
  }else{
    legend.textContent=r.export_error||(r.export_status==="pending"?"评分已就绪，骨架视频正在导出。":"当前回放为练习原视频。");
  }
  pendingExport = !m.annotated && r.export_status==="pending" ? path : null;
  reportScore(r);
  reportRecognition(r);
  reportTimeline(r);
  $("download").href=api+path;$("download").hidden=false;
  const practiceLink=$("practice-in-chat");
  if(practiceLink){
    const chat=new URL($("rag-link").href);
    chat.searchParams.set("assessment",id);
    practiceLink.href=chat.href;practiceLink.hidden=false;
  }
  const url=new URL(location.href);url.searchParams.set("assessment",id);window.history.replaceState(null,"",url);
}
async function refreshExport(){
  const path=pendingExport;
  const media=await request(path+"/media");
  if(path!==pendingExport || media.export_status==="pending") return;
  pendingExport=null;
  const legend=$("practice-legend");
  if(!media.annotated){legend.textContent=media.export_error||"当前回放为练习原视频。";return}
  legend.replaceChildren(clickButton("骨架视频已就绪，切换回放",()=>{
    setPracticeVideo(media.annotated,$("practice-video").currentTime*1000);
    $("practice-caption").textContent="骨骼标注";legend.textContent="当前为骨架回放。";
  }));
}
function liveControls(running){
  $("live-start").disabled=running;$("live-stop").disabled=!running;$("live-reference").disabled=running;
  if(!running){
    $("live-frame").hidden=true;$("live-frame").removeAttribute("src");
    $("live-empty").hidden=false;$("live-empty").textContent="摄像头已关闭";
  }
}
async function stopLive(){
  liveGeneration++;
  const id=liveId;liveId=null;liveControls(false);
  if(id) await request(livePath()+"/"+id+"/stop","POST");
}
async function startLive(){
  const generation=++liveGeneration;
  const [rid,v]=$("live-reference").value.split("/");
  const query=rid?"?"+new URLSearchParams({reference_id:rid,version:v}):"";
  liveControls(true);$("live-empty").textContent="正在打开本机摄像头…";
  $("live-state").textContent="等待练习";$("live-result").textContent="";$("live-cue").textContent="";$("live-perf").textContent="";
  let id, seq=0;
  try{
    id=(await request(livePath()+query,"POST")).session_id;
    if(liveGeneration!==generation || $("live").hidden){
      await request(livePath()+"/"+id+"/stop","POST");
      if(liveGeneration===generation) liveControls(false);
      return;
    }
    liveId=id;
    if($("live").hidden || !$("live-start").disabled) return;
    while(liveId===id){
      const frame=await request(livePath()+"/"+id+"?after="+seq+"&shown="+seq);
      if(liveId!==id) break;
      if(frame.stopped){$("live-cue").textContent=frame.error||"练习已停止";break}
      if(frame.waiting) continue;
      const img=$("live-frame");img.src="data:image/jpeg;base64,"+frame.image;
      await img.decode();if(liveId!==id) break;
      img.hidden=false;$("live-empty").hidden=true;
      $("live-state").textContent=frame.phase||"等待可靠匹配";
      $("live-cue").textContent=frame.cue||"";
      if(liveExercise==="squat"){
        $("live-state").textContent+=" · 已完成 "+frame.count+" 次";
        if(frame.incomplete && (!frame.last || frame.incomplete.end_ms>frame.last.end_ms)) $("live-result").textContent="上次动作未计次 · "+frame.incomplete.reason;
        else if(frame.last) $("live-result").textContent="上次完整动作 "+frame.last.score+" 分 · "+sec(frame.last.duration_ms)+" s · 参考时长的 "+frame.last.tempo_ratio+" 倍 · "+(frame.last.deviation||"未见持续偏差");
      }else{
        $("live-result").textContent=frame.reference_ms==null?"":"对应参考 "+sec(frame.reference_ms)+" s · 当前姿态匹配 "+frame.frame_score+" 分";
      }
      $("live-perf").textContent=frame.provider+" · "+frame.fps+" FPS · 反馈就绪 P95 "+frame.feedback_p95_ms+" ms · 显示确认 P95 "+(frame.display_p95_ms??"—")+" ms · 系统 CPU "+frame.cpu_percent+"% · 已丢弃 "+frame.dropped+" 帧";
      seq=frame.seq;
      await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));
    }
  }finally{
    if(!id && generation===liveGeneration) liveControls(false);
    else if(liveId===id) await stopLive();
  }
}
const workspaceStyles = `
#studio {
  --ink: #142d29;
  --muted: #526660;
  --line: #d7e0db;
  --teal: #126a55;
  --paper: #f3f5f1;
  --deep: #173e35;
  --amber: #ac601f;
  color-scheme: light;
  background: var(--paper);
  font-family: Inter, "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  font-variant-numeric: tabular-nums;
}
#studio .mast { background: #fbfcf8; border-bottom: 1px solid var(--line); }
#studio .mast-inner, #studio .workspace { max-width: 1536px; padding-inline: clamp(18px, 3.5vw, 54px); }
#studio .mast-inner { display: flex; height: 72px; gap: 28px; }
#studio .mast strong { color: var(--ink); gap: 10px; font-size: 18px; white-space: nowrap; }
#studio .mark { display: grid; place-items: center; width: 32px; height: 32px; background: var(--deep); border-radius: 10px 4px 10px 4px; color: #c9efc6; font: 34px/1 Georgia, serif; }
#studio nav { gap: 3px; border: 0; }
#studio nav button { min-height: 38px; padding: 7px 14px; border: 1px solid transparent; border-radius: 7px; white-space: nowrap; font-size: 14px; }
#studio nav button:hover { background: #eef3ed; }
#studio nav #rag-link { align-self: center; padding: 7px; font-size: 14px; white-space: nowrap; text-align: center; text-decoration: none; }
#studio nav #rag-link:hover { text-decoration: underline; }
#studio nav button[aria-current=page] { color: var(--deep); border-color: #d5e4d7; background: #e7efe6; }
#studio #pose-provider { color: var(--muted); font-size: 12px; text-align: right; }
#studio .workspace { padding-bottom: 64px; }
#studio .heading { margin: 30px 0 21px; }
#studio h1 { font-size: clamp(26px, 2.7vw, 38px); line-height: 1.2; letter-spacing: -.035em; }
#studio .heading p { margin: 7px 0 0; font-size: 14px; }
#studio .actions { gap: 8px; flex-wrap: wrap; }
#studio button, #studio input:not([type=checkbox]), #studio select { border-color: var(--line); border-radius: 7px; }
#studio button { min-height: 40px; padding: 8px 14px; font-size: 14px; }
#studio button:hover { background: #edf4ee; }
#studio .primary { background: var(--teal); color: white; border-color: var(--teal); }
#studio .primary:hover { background: #0c503f; }
#studio button:disabled { cursor: default; }
#studio :focus-visible { outline: 3px solid #328778; outline-offset: 2px; }
#studio .reference-setting { display: grid; grid-template-columns: max-content minmax(0,22rem); align-items: center; gap: 10px; margin: 0 0 16px; font-size: 14px; }
#studio .comparison { gap: 14px; grid-template-columns: minmax(0,2fr) minmax(240px,1fr); align-items: start; }
#studio article, #studio .item, #studio .empty { border-radius: 12px; border: 1px solid var(--line); padding: clamp(16px,1.5vw,23px); background: #fff; min-width: 0; }
#studio h2 { font-size: 18px; letter-spacing: -.015em; line-height: 1.35; }
#studio .comparison article > h2 { margin-bottom: 8px; }
#studio #reference-choice { margin: 0; min-width: 0; min-height: 36px; font-size: 14px; background-color: #f5f7f3; padding-right: 23px; }
#studio #recognition {margin-top:18px}
#studio .form-intervals {display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr)); gap:8px; margin-top:14px}
#studio .form-intervals button {display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; font-variant-numeric:tabular-nums; gap:6px; text-align:left}
#studio .form-intervals strong {overflow-wrap:anywhere;flex:1}
#studio .form-intervals span {color:var(--teal)}
#studio .visual-motion {display:grid;justify-items:start;gap:10px}
#studio .form-intervals + .visual-motion {border-top:1px solid #d9e3e3;margin-top:16px;padding-top:16px}
#studio select { appearance: auto; }
#studio .subhead { display: block; margin: 0 0 12px; min-height: 36px; line-height: 20px; font-size: 13px; padding: 8px 0; }
#studio .screen { aspect-ratio: 16/9; border: 0; border-radius: 7px; background: #eaf0e9; color: #3b564a; }
#studio .screen > span:not([hidden]) { display: grid; justify-items: center; gap: 5px; font-size: 13px; }
#studio .screen > span > strong { color: #365446; font-size: 16px; }
#studio .screen video, #studio #live-frame { background: #14231f; }
#studio .comparison article > small { font-size: 12px; line-height: 1.6; margin-top: 10px; }
#studio .scores { color: #eff7ee; background: var(--deep); border-color: var(--deep); }
#studio .scores h2 { color: #eff7ee; font-size: 16px; }
#studio .score { margin: 0 0 7px; gap: 8px; }
#studio .score b { color: #d7f4c5; font-weight: 600; letter-spacing: -.055em; font-size: clamp(42px,4.1vw,66px); }
#studio .score span, #studio #score-components, #studio #quality { color: #c6d9cf; }
#studio #score-components { display: flex; flex-wrap: wrap; gap: 3px 10px; margin: 7px 0; font-size: 12px; }
#studio #score-components:empty { display: none; }
#studio .metric { grid-template-columns: 55px minmax(0,1fr) 38px; gap: 8px; margin: 6px 0; line-height: 1.45; color: #e3eee7; }
#studio .metric meter { height: 5px; background: #406055; }
#studio .metric meter::-webkit-meter-bar { height: 5px; background: #406055; border-radius: 4px; }
#studio .metric meter::-webkit-meter-optimum-value { background: #acd6a4; border-radius: 4px; }
#studio .metric meter::-moz-meter-bar { background: #acd6a4; }
#studio .metric.unscored meter { opacity: .52; }
#studio #quality { display: block; padding-top: 10px; border-top: 1px solid #436258; line-height: 1.6; }
#studio .quality-measure { display: flex; justify-content: space-between; gap: 8px; }
#studio .quality-measure b { color: #f1f7f0; }
#studio .quality-reason { display: block; margin-top: 5px; }
#studio .scores .metric > span, #studio .scores .metric > b { color: #e3eee7; }
#studio #score-components > span, #studio .quality-measure > span, #studio .quality-reason { color: #c6d9cf; }
#studio .evidence { margin-top: 18px; }
#studio #download, #studio #practice-in-chat { color: var(--teal); font-size: 13px; font-weight: 600; text-underline-offset: 3px; }
#studio #timeline { height: auto; margin: 16px 0 5px; background: transparent; display: grid; gap: 5px; }
#studio #timeline:empty { display: none; }
#studio .timeline-lane { display: grid; grid-template-columns: 62px minmax(0,1fr); align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }
#studio .timeline-track { position: relative; height: 18px; background: repeating-linear-gradient(to right, #dce3dc 0 1px, transparent 1px 25%), #eff2ed; border-radius: 3px; overflow: hidden; }
#studio .timeline-track::after { content: ""; position: absolute; top: 0; bottom: 0; left: clamp(0px,var(--playhead,0%),calc(100% - 2px)); width: 2px; background: var(--deep); pointer-events: none; z-index: 3; }
#studio #timeline button { min-height: 0; height: 12px; top: 3px; min-width: 3px; border-radius: 2px; padding: 0; background: var(--amber); opacity: .88; }
#studio #timeline button.track-gap { background: #566d72; }
#studio #timeline button:hover { opacity: 1; outline: 2px solid var(--deep); z-index: 2; }
#studio .axis { margin-left: 70px; color: var(--muted); font-size: 12px; }
#studio .event-tools, #studio .event-pager { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
#studio .event-tools { border-top: 1px solid var(--line); padding: 16px 0 8px; }
#studio #events h3 { color: var(--ink); font-size: 15px; }
#studio .event-tools select { width: auto; min-height: 36px; font-size: 13px; }
#studio #events .event-row { width: 100%; min-height: 50px; display: grid; grid-template-columns: minmax(104px,145px) 1fr auto; align-items: center; column-gap: 12px; padding: 9px 10px; margin: 0; }
#studio #events button:hover, #studio #events .event-row.selected { background: #eef4ed; }
#studio .event-time { color: var(--muted); font-size: 13px; }
#studio .event-body strong { color: var(--ink); font-size: 14px; }
#studio .event-body small, #studio .item small { margin: 3px 0 0; }
#studio .jump { color: var(--teal); font-size: 13px; font-weight: 600; }
#studio .event-pager { justify-content: flex-end; margin: 8px 0 12px; color: var(--muted); font-size: 13px; }
#studio #events .event-pager button { width: auto; margin: 0; border: 1px solid var(--line); border-radius: 6px; padding: 6px 12px; text-align: center; }
#studio #events details { margin: 0; padding: 9px 0; border-top: 1px solid var(--line); }
#studio #events summary { color: var(--ink); font-size: 14px; padding: 4px 0; }
#studio .review-empty, #studio .empty { padding: 18px; background: #f5f7f3; color: var(--muted); border-radius: 7px; font-size: 14px; }
#studio .item { margin: 8px 0; padding-block: 15px; }
#studio .item-title { display: flex; align-items: center; flex-wrap: wrap; gap: 9px; }
#studio .item > div:first-child { min-width: 0; overflow-wrap: anywhere; }
#studio .state-label { padding: 2px 8px; border-radius: 5px; background: #eef1ed; color: #52615a; font-size: 12px; }
#studio .state-label:is([data-status=ready],[data-status=published],[data-status=completed]) { background: #e3f1e4; color: #23573d; }
#studio .state-label:is([data-status=processing],[data-status=running],[data-status=queued]) { background: #f7efd7; color: #715316; }
#studio .state-label:is([data-status=failed],[data-status=rejected]) { background: #f6e7df; color: #873d25; }
#studio dialog { width: min(520px,calc(100vw - 24px)); max-height: 90dvh; padding: clamp(18px,3vw,30px); border-radius: 14px; }
#studio dialog::backdrop { background: #0b211bbc; }
#studio #review { width: min(760px,calc(100vw - 24px)); }
#studio dialog input[type=file] { padding: 12px; background: #f4f7f2; border: 1px dashed #92afa1; }
#studio dialog input::file-selector-button { margin-right: 10px; padding: 6px 10px; border: 1px solid var(--line); border-radius: 5px; background: white; color: var(--ink); }
#studio dialog button[type=submit] { width: 100%; margin-top: 10px; }
#studio .check input { flex: none; accent-color: var(--teal); }
#studio #live .screen { max-height: 60vh; aspect-ratio: 4/3; }
@media (max-width: 950px) {
  #studio .comparison { grid-template-columns: minmax(0,1fr); }
  #studio .scores { grid-column: 1/-1; display: grid; grid-template-columns: minmax(125px,.8fr) minmax(170px,1fr) minmax(150px,.85fr); column-gap: 22px; align-content: start; }
  #studio .scores h2, #studio .score, #studio #score-components { grid-column: 1; }
  #studio #bars { grid-area: 1/2/4/3; display: block; }
  #studio #quality { grid-area: 1/3/4/4; border: 0; margin: 0; padding: 0; }
}
@media (max-width: 760px) {
  #studio .mast-inner { height: auto; display: grid; grid-template-columns: 1fr auto; gap: 8px; padding-top: 12px; }
  #studio nav { grid-column: 1/-1; grid-row: 2; display: grid; grid-template-columns: repeat(auto-fit,minmax(58px,1fr)); padding-bottom: 5px; }
  #studio nav button { min-height: 40px; padding-inline: 2px; }
  #studio #pose-provider { grid-area: 1/2; }
  #studio .heading { margin: 22px 0 16px; }
}
@media (max-width: 650px) {
  #studio .mast-inner, #studio .workspace { padding-inline: 14px; }
  #studio .heading { gap: 12px; }
  #studio .comparison { grid-template-columns: minmax(0,1fr); gap: 10px; }
  #studio .scores { grid-column: 1; grid-template-columns: minmax(112px,.82fr) minmax(0,1fr); gap: 0 15px; }
  #studio #quality { grid-area: auto; grid-column: 1/-1; margin-top: 9px; border-top: 1px solid #436258; padding-top: 8px; }
  #studio #bars { grid-area: 1/2/4/3; }
  #studio .metric { grid-template-columns: 42px minmax(0,1fr) 32px; gap: 4px; }
  #studio .heading-actions { width: 100%; justify-content: flex-start; }
  #studio #events .event-row { grid-template-columns: 1fr auto; gap: 3px 10px; padding: 10px 4px; }
  #studio .event-time { grid-column: 1; }
  #studio .event-body { grid-column: 1; }
  #studio .event-row .jump { grid-area: 1/2/3/3; }
  #studio .item { align-items: flex-start; flex-direction: column; }
  #studio .item .actions { justify-content: flex-start; }
  #studio input:not([type=checkbox]), #studio select { font-size: 16px; }
}
@media (max-width: 360px) {
  #studio .workspace, #studio .mast-inner { padding-inline: 9px; }
  #studio .mast strong { font-size: 15px; }
  #studio .scores { gap: 0 8px; }
}
`;

function setupWorkspace(){
  const studio=$("studio");
  // Gradio caches the initial shell. Install the interactive component styles
  // with this module so an already running local server can update on refresh.
  // Gradio also prefixes its cached CSS with version-specific class selectors.
  const style=node("style");style.textContent=workspaceStyles.replaceAll("#studio","#studio-shell #studio");
  studio.prepend(style);
  const header=studio.querySelector(".mast-inner"), nav=studio.querySelector("nav");
  if(nav.parentElement!==header) header.insertBefore(nav,$("pose-provider"));
  if(!$("report-history")){
    const heading=$("new-assessment").parentElement, actions=node("div",null,"actions heading-actions");
    const historyButton=node("button","查看历史报告");historyButton.id="report-history";
    actions.append(historyButton,$("new-assessment"));heading.append(actions);
  }
  $("report-history").onclick=guard(()=>{tab("tasks");return history()});
  const oldReferenceCard=$("reference-video")?.closest("article");
  if(oldReferenceCard){
    const setting=node("label","评分参考模板","reference-setting");
    setting.append($("reference-choice"));
    oldReferenceCard.closest(".comparison").before(setting);
    oldReferenceCard.remove();
  }
  $("practice-empty").replaceChildren(node("strong","等待练习视频"),node("span","选择参考模板后即可上传"));
  const recognition=node("article");recognition.id="recognition";recognition.hidden=true;
  $("assess").querySelector(".comparison").after(recognition);
  const hint=node("small","请让手脚完整入镜，浅色衣服尽量搭配深色背景。系统按示范标记识别招式，骨架不足时会尝试比较画面运动。");
  hint.id="auto-hint";hint.hidden=true;$("upload-form").elements.file.closest("label").after(hint);
  $("practice-video").closest("article").querySelector("small").id="practice-legend";
  const scoreCard=$("score").closest("article");
  if(!$("score-title")) scoreCard.querySelector("h2").id="score-title";
  if(!$("score-components")){
    const components=node("p");components.id="score-components";$("bars").before(components);
  }
  $("upload").setAttribute("aria-labelledby","upload-title");
  if (!$("upload-progress")) {
    const box = node("div"), meter = node("progress"), label = node("small");
    box.id = "upload-progress"; box.hidden = true;
    meter.id = "upload-meter"; meter.setAttribute("aria-label", "视频上传进度");
    label.id = "upload-state"; label.setAttribute("role", "status");
    box.append(meter, label); $("form-error").before(box);
  }
  $("review").querySelector("h2").id="review-title";
  $("review").setAttribute("aria-labelledby","review-title");
}
export async function start(){
  for(let i=0;!$("studio") && i<100;i++) await new Promise(r=>setTimeout(r,50));
  if(!$("studio")||$("studio").dataset.ready)return;
  setupWorkspace();
  const exercise=$("upload-form").elements.exercise;
  if(exercise && !exercise.querySelector('option[value="taichi"]')) liveExercise="squat";
  $("studio").dataset.ready="true";bars();
  const status=await request("/status");
  if ($("rag-link") && status.rag_url) $("rag-link").href = status.rag_url;
  hasSkeleton=status.skeleton_playback;
  canRecognize=!!status.recognition_version;
  streamUpload=!!status.stream_upload;
  $("pose-provider").textContent="姿态模型 · "+status.provider+(status.skeleton_joints?" · "+status.skeleton_joints+" 点骨架":"");
  for(const b of document.querySelectorAll("#studio nav button")){
    b.onclick=guard(async()=>{tab(b.dataset.tab);if(["library","live"].includes(b.dataset.tab))await loadRefs();if(b.dataset.tab==="tasks")await history()});
  }
  $("new-assessment").onclick=guard(()=>openForm(selected?"assessment":"reference"));$("new-reference").onclick=guard(()=>openForm("reference"));
  if($("live-start")){
    $("live-start").onclick=guard(startLive);$("live-stop").onclick=guard(stopLive);
    window.addEventListener("pagehide",()=>{if(liveId) navigator.sendBeacon(api+livePath()+"/"+liveId+"/stop")});
  }
  if(exercise) exercise.onchange=e=>{
    if(e.target.form.elements.motion_profile) e.target.form.elements.motion_profile.disabled=mode==="assessment" || e.target.value==="squat";
    if(e.target.value==="squat"){
      const f=e.target.form;
      f.elements.view.value="side";f.elements.side.value="neutral";
      if(!f.elements.action_id.value) f.elements.action_id.value="深蹲";
    }
  };
  $("close-upload").onclick=()=>{
    if(uploadRequest) uploadRequest.abort();
    else $("upload").close();
  };
  $("upload").oncancel=e=>{
    if(uploadRequest){ e.preventDefault(); if(!$("close-upload").disabled) uploadRequest.abort(); }
  };
  $("close-review").onclick=()=>$("review").close();
  $("review").onclose=()=>{
    const video=$("review-video");
    video.onerror=null;video.onloadeddata=null;video.pause();video.removeAttribute("src");video.load();review=null;
  };
  $("publish").onclick=guard(async()=>{
    if(!review)return;
    if(!$("review-check").checked){$("review-check").focus();return}
    await request("/references/"+review.reference_id+"/publish?version="+review.version+"&confirmed=true","POST");
    $("review").close();await loadRefs();$("notice").textContent="参考模板已发布。";
  });
  $("refresh").onclick=guard(history);$("reference-choice").onchange=()=>{
    pick();const url=new URL(location.href);url.searchParams.delete("assessment");window.history.replaceState(null,"",url);
  };
  $("upload-form").onsubmit=async e=>{
    e.preventDefault();const f=e.target, submit=f.querySelector("button[type=submit]");
    if(submit.disabled)return;
    submit.disabled=true;
    try{
      const input=new FormData(f), file=input.get("file");
      const maxMB=Number(f.elements.file.dataset.maxMb);
      if(file.size>maxMB*1_000_000)throw new Error(`单个视频文件不能超过 ${maxMB} MB`);
      $("form-error").textContent="";
      if(!file.size)throw new Error("请选择有内容的视频文件。");
      const metadata={action_id:input.get("action_id"),exercise:f.elements.exercise?.value,view:input.get("view"),side:input.get("side"),source:input.get("source"),
        start_ms:Math.round(Number(input.get("start"))*1000),end_ms:input.get("end")?Math.round(Number(input.get("end"))*1000):null,
        phase_ms:mode==="reference"&&input.get("phases").trim()?input.get("phases").split(/[,，]/).map(s=>Math.round(Number(s)*1000)):[]};
      if(mode==="reference" && input.get("phase_names")?.trim()){
        metadata.phase_names=input.get("phase_names").split(/[,，]/).map(s=>s.trim());
        if(metadata.phase_names.some(s=>!s)||metadata.phase_names.length!==metadata.phase_ms.length+1)
          throw new Error("每个阶段须填写一个招式名，名称数量应比分界点多一个。");
      }
      if(mode==="reference" && f.elements.motion_profile && !f.elements.motion_profile.disabled)
        metadata.overrides={...updating?.metadata.overrides,motion_profile:f.elements.motion_profile.value};
      const params=new URLSearchParams();
      const auto=mode==="assessment"&&selected===automatic;
      if(mode==="assessment"&&!auto){params.set("reference_id",selected.reference_id);params.set("reference_version",selected.version)}
      else if(updating)params.set("reference_id",updating.reference_id);
      await sendVideo(auto?"recognize":mode,file,metadata,params);$("upload").close();tab("tasks");await history();
    }catch(err){$("form-error").textContent=err.message}finally{submit.disabled=false}
  };
  await loadRefs(true);
  const query=new URLSearchParams(location.search);
  const reportId=query.get("assessment");
  if(reportId) await guard(showReport)(reportId);
  else if(query.get("tab")==="library") tab("library");
  clearInterval(timer);timer=setInterval(guard(async()=>{
    if(!$("tasks").hidden)await history();
    else if(!$("assess").hidden && pendingExport)await refreshExport();
    else if(!$("library").hidden&&!$("review").open&&!$("upload").open)await loadRefs();
    else if(!$("assess").hidden && refs.some(r=>r.status==="processing"))await loadRefs();
  }),2200);
}

