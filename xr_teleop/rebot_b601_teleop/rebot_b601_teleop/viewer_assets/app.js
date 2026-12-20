'use strict';
const $=id=>document.getElementById(id);
const state={data:null,episode:0,index:0,time:0,playing:false,lastTick:0,charts:[],scope:'all',gap:null,load:0};
const colors={obs:'#178b7a',action:'#df9b47',grid:'#edf1f5',text:'#97a3b1',gap:'#fbefe8'};
let toastTimer,imageToken=0;
function fmt(v,d=2){return Number.isFinite(v)?v.toFixed(d):'—';}
function clock(seconds){
  if(!Number.isFinite(seconds))return '—';
  const ms=Math.max(0,Math.round(seconds*1000));
  return `${String(Math.floor(ms/60000)).padStart(2,'0')}:${String(Math.floor(ms/1000)%60).padStart(2,'0')}.${String(ms%1000).padStart(3,'0')}`;
}
function toast(message){$('toast').textContent=message;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,3200);}
function node(tag,className,text){const e=document.createElement(tag);if(className)e.className=className;if(text!==undefined)e.textContent=text;return e;}
async function request(url){const response=await fetch(url);const body=await response.json();if(!response.ok)throw Error(body.error||`HTTP ${response.status}`);return body;}
function nearest(t){
  const a=state.data.time;let lo=0,hi=a.length;
  while(lo<hi){const mid=(lo+hi)>>1;if(a[mid]<t)lo=mid+1;else hi=mid;}
  if(lo===0)return 0;if(lo===a.length)return a.length-1;
  return t-a[lo-1]<=a[lo]-t?lo-1:lo;
}
function gapAt(t){return state.data.gaps.find(g=>t>g.start+.001&&t<g.end-.001)||null;}
function stop(){state.playing=false;$('play').setAttribute('aria-label','播放');$('play').querySelector('use').setAttribute('href','#icon-play');}
function setIndex(index,{announce=false}={}){
  if(!state.data?.meta.rows)return;
  const previous=state.index;
  index=Math.max(0,Math.min(state.data.meta.rows-1,Math.trunc(Number(index)||0)));
  state.index=index;state.time=state.data.time[index];state.gap=null;
  if(state.scope!=='all'){
    const segment=state.data.segments[Number(state.scope)];
    if(index<segment.first||index>segment.last){state.scope='all';$('scope').value='all';}
  }
  if(announce&&Math.abs(index-previous)===1){
    const delta=Math.abs(state.data.time[index]-state.data.time[previous]);
    if(state.data.meta.timed&&delta>.1)toast(`已跨过 ${fmt(delta)} 秒的数据空档`);
  }
  updateSnapshot();loadImages();drawAll();
}
function setTime(t){
  if(!state.data?.meta.rows)return;
  t=Math.max(0,Math.min(state.data.meta.duration,t));const gap=gapAt(t);
  if(!gap){setIndex(nearest(t));return;}
  state.time=t;state.gap=gap;imageToken++;
  updateSnapshot();clearImages('此时没有保存的图像','采样空档 · 无补帧');drawAll();
}
function clearImages(message,overlay='无采样'){
  for(const cam of ['base','wrist']){
    $(cam+'-image').hidden=true;$(cam+'-placeholder').hidden=false;
    $(cam+'-placeholder').textContent=message;$(cam+'-frame').textContent=overlay;
  }
}
async function loadImages(){
  if(!state.data.meta.rows){clearImages('空 episode，没有保存的配对记录');return;}
  const token=++imageToken,index=state.index,time=state.data.time[index];
  const frames=await Promise.all(['base_camera','wrist_camera'].map(camera=>new Promise(resolve=>{
    const frame=new Image();
    frame.onload=()=>resolve(frame);frame.onerror=()=>resolve(null);
    frame.src=`/api/frame?episode=${state.episode}&camera=${camera}&index=${index}`;
  })));
  if(token!==imageToken||state.gap)return;
  // Commit both saved images together so neither camera advances independently.
  ['base','wrist'].forEach((role,i)=>{
    const frame=frames[i],image=$(role+'-image');image.hidden=!frame;
    $(role+'-placeholder').hidden=!!frame;
    if(!frame){$(role+'-placeholder').textContent='该帧 JPEG 无法解码';return;}
    image.src=frame.src;
    $(role+'-resolution').textContent=`${frame.naturalWidth} × ${frame.naturalHeight}`;
    $(role+'-frame').textContent=`FRAME ${String(index).padStart(4,'0')}  ·  ${clock(time)}`;
  });
}
function updateSnapshot(){
  const d=state.data;if(!d)return;const n=d.meta.rows,i=state.index,missing=!!state.gap||!n;
  $('current-time').textContent=clock(state.time);$('seek').value=state.time;
  $('frame-counter').textContent=n?(missing?'采样空档':`第 ${i+1} / ${n} 条记录`):'没有配对记录';
  $('row-input').value=i;$('snapshot-index').textContent=missing?'无记录':`ROW ${i}`;
  $('gap-notice').hidden=!state.gap;
  if(state.gap)$('gap-message').textContent=`${clock(state.gap.start)}—${clock(state.gap.end)} 没有保存记录，空档 ${fmt(state.gap.duration)} 秒`;
  $('joint-table').replaceChildren();
  for(let j=0;j<6;j++){
    const row=node('tr');row.append(node('td','',`J${j+1}`),node('td','',missing?'—':fmt(d.series.obs_qpos[i][j])),node('td','',missing?'—':fmt(d.series.action_qpos[i][j])));$('joint-table').append(row);
  }
  $('eef-position').replaceChildren(node('strong','','末端位置 · mm'));
  const xyz=missing?'X —　 Y —　 Z —':d.series.obs_pos[i].map((v,j)=>`${['X','Y','Z'][j]} ${fmt(v,1)}`).join('　');
  $('eef-position').append(node('span','',xyz));
  $('grip-obs').textContent=missing?'—':d.series.obs_gripper[i]===1?'1 闭合':'0 张开';
  $('grip-action').textContent=missing?'—':d.series.action_gripper[i]===1?'1 闭合':'0 张开';
  for(const el of document.querySelectorAll('.event'))el.classList.toggle('selected',Number(el.dataset.index)===i&&!missing);
  for(const c of state.charts){
    c.obsValue.textContent=missing?'—':fmt(d.series[c.obs][i][c.axis],c.digits);
    c.actionValue.textContent=missing||!c.action?'':fmt(d.series[c.action][i][c.axis],c.digits);
  }
}
function scopeRange(){
  const d=state.data;if(!d.meta.rows)return [0,1];
  if(state.scope==='all')return [d.time[0],Math.max(d.time.at(-1),.001)];
  const s=d.segments[Number(state.scope)];return [s.start,Math.max(s.end,s.start+.001)];
}
function configureCanvas(canvas){
  const r=canvas.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2),w=Math.max(1,r.width),h=Math.max(1,r.height);
  canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
  const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);return {ctx,w,h};
}
function drawChart(canvas,obs,action,axis,{step=false}={}){
  const {ctx,w,h}=configureCanvas(canvas);const d=state.data;if(!d)return;
  const pad={left:37,right:10,top:14,bottom:24},pw=w-pad.left-pad.right,ph=h-pad.top-pad.bottom;
  const [t0,t1]=scopeRange(),x=t=>pad.left+(t-t0)/(t1-t0)*pw;
  const indices=d.time.map((t,i)=>t>=t0&&t<=t1?i:-1).filter(i=>i>=0);
  const get=(key,i)=>axis===null?d.series[key][i]:d.series[key][i][axis];
  let values=[];for(const i of indices){values.push(get(obs,i));if(action)values.push(get(action,i));}
  values=values.filter(Number.isFinite);
  let low=values.length?Math.min(...values):0,high=values.length?Math.max(...values):1;
  if(step){low=-.15;high=1.15;}else{const margin=Math.max((high-low)*.13,high===low?Math.max(.02,Math.abs(high)*.002):.001);low-=margin;high+=margin;}
  const y=v=>pad.top+(high-v)/(high-low)*ph;
  ctx.clearRect(0,0,w,h);ctx.font='9px Consolas, monospace';
  for(const gap of d.gaps){
    const left=Math.max(t0,gap.start),right=Math.min(t1,gap.end);if(right<=left)continue;
    ctx.fillStyle=colors.gap;ctx.fillRect(x(left),pad.top,x(right)-x(left),ph);
    ctx.strokeStyle='#e9d3c6';ctx.lineWidth=.6;ctx.setLineDash([2,3]);
    for(const t of [left,right]){ctx.beginPath();ctx.moveTo(x(t),pad.top);ctx.lineTo(x(t),pad.top+ph);ctx.stroke();}ctx.setLineDash([]);
  }
  for(let k=0;k<3;k++){
    const v=low+(high-low)*k/2,py=y(v);ctx.strokeStyle=colors.grid;ctx.lineWidth=.7;ctx.beginPath();ctx.moveTo(pad.left,py);ctx.lineTo(w-pad.right,py);ctx.stroke();
    ctx.fillStyle=colors.text;ctx.textAlign='right';ctx.fillText(Math.abs(v)>=100?v.toFixed(0):Math.abs(v)>=10?v.toFixed(1):v.toFixed(2),pad.left-5,py+3);
  }
  for(let k=0;k<3;k++){const t=t0+(t1-t0)*k/2;ctx.textAlign=k===0?'left':k===2?'right':'center';ctx.fillStyle=colors.text;ctx.fillText(`${t.toFixed(1)}${d.meta.timed?'s':''}`,x(t),h-7);}
  ctx.save();ctx.beginPath();ctx.rect(pad.left,pad.top,pw,ph);ctx.clip();
  function line(key,color,dashed){
    ctx.strokeStyle=color;ctx.lineWidth=1.45;ctx.setLineDash(dashed?[4,3]:[]);ctx.beginPath();let previous=null;
    for(const i of indices){const value=get(key,i);if(!Number.isFinite(value)){previous=null;continue;}
      const px=x(d.time[i]),py=y(value),discontinuous=previous===null||(d.meta.timed&&d.time[i]-d.time[previous]>.1);
      if(discontinuous){ctx.moveTo(px,py);}else if(step){ctx.lineTo(px,y(get(key,previous)));ctx.lineTo(px,py);}else ctx.lineTo(px,py);
      previous=i;
    }ctx.stroke();ctx.setLineDash([]);
    if(indices.length<5){ctx.fillStyle=color;for(const i of indices){const value=get(key,i);if(Number.isFinite(value)){ctx.beginPath();ctx.arc(x(d.time[i]),y(value),2,0,Math.PI*2);ctx.fill();}}}
  }
  line(obs,colors.obs,false);if(action)line(action,colors.action,true);
  if(state.time>=t0&&state.time<=t1){ctx.strokeStyle='#687f8e80';ctx.lineWidth=1;ctx.setLineDash([2,3]);ctx.beginPath();ctx.moveTo(x(state.time),pad.top);ctx.lineTo(x(state.time),pad.top+ph);ctx.stroke();ctx.setLineDash([]);
    if(!state.gap&&d.meta.rows){for(const [key,color] of [[obs,colors.obs],[action,colors.action]]){if(!key)continue;const val=get(key,state.index);if(Number.isFinite(val)){ctx.fillStyle=color;ctx.beginPath();ctx.arc(x(state.time),y(val),2.6,0,Math.PI*2);ctx.fill();}}}
  }
  ctx.restore();
  canvas._plot={left:pad.left,width:pw,t0,t1};
}
function drawTimeline(){
  const {ctx,w,h}=configureCanvas($('timeline')),d=state.data;if(!d)return;
  const duration=Math.max(d.meta.duration,.001),x=t=>t/duration*w;
  ctx.clearRect(0,0,w,h);ctx.fillStyle='#eaf0f4';ctx.fillRect(0,12,w,5);
  for(const segment of d.segments){ctx.fillStyle='#b9dcd3';ctx.fillRect(x(segment.start),12,Math.max(2,x(segment.end)-x(segment.start)),5);}
  for(const gap of d.gaps){ctx.fillStyle='#efd3bd';ctx.fillRect(x(gap.start),9,x(gap.end)-x(gap.start),11);if(x(gap.end)-x(gap.start)>110){ctx.font='9px sans-serif';ctx.textAlign='center';ctx.fillStyle='#b58c70';ctx.fillText(`无采样 ${fmt(gap.duration)}s`,(x(gap.start)+x(gap.end))/2,7);}}
  ctx.fillStyle='#4aab96';ctx.fillRect(0,13,x(state.time),3);
}
function drawAll(){
  if(!state.data)return;drawTimeline();
  for(const c of state.charts)drawChart(c.canvas,c.obs,c.action,c.axis);
  drawChart($('gripper-chart'),'obs_gripper','action_gripper',null,{step:true});
}
function chartClick(event){
  const canvas=event.currentTarget,p=canvas._plot;if(!p||!state.data.meta.rows)return;
  const x=event.clientX-canvas.getBoundingClientRect().left;
  const time=p.t0+Math.max(0,Math.min(1,(x-p.left)/p.width))*(p.t1-p.t0);
  stop();setTime(time);
}
function buildCharts(){
  const metric=$('metric').value;
  const specs={qpos:{labels:['J1','J2','J3','J4','J5','J6'],obs:'obs_qpos',action:'action_qpos',digits:2},qvel:{labels:['J1','J2','J3','J4','J5','J6'],obs:'obs_qvel',digits:3},qtau:{labels:['J1','J2','J3','J4','J5','J6'],obs:'obs_qtau',digits:3},pos:{labels:['X','Y','Z'],obs:'obs_pos',action:'action_pos',digits:1},quat:{labels:['qw','qx','qy','qz'],obs:'obs_quat',action:'action_quat',digits:3}};
  const spec=specs[metric];$('charts').replaceChildren();state.charts=[];$('action-legend').hidden=!spec.action;
  spec.labels.forEach((name,axis)=>{
    const card=node('article','chart-card'),heading=node('div','chart-card-heading'),values=node('span','chart-values');
    const obs=node('span','obs-number','—'),action=node('span','action-number','—');values.append(obs,action);heading.append(node('strong','',name),values);
    const canvas=node('canvas');canvas.setAttribute('aria-label',`${name} ${$('metric').selectedOptions[0].textContent}曲线`);canvas.addEventListener('click',chartClick);
    card.append(heading,canvas);$('charts').append(card);state.charts.push({canvas,obs:spec.obs,action:spec.action,axis,digits:spec.digits,obsValue:obs,actionValue:action});
  });updateSnapshot();drawAll();
}
function renderEvents(){
  $('event-list').replaceChildren();$('event-count').textContent=state.data.events.length;
  for(const event of state.data.events){
    const button=node('button',`event ${event.kind}`);button.dataset.index=event.index;
    const content=node('span','event-main');content.append(node('span','event-title',event.title),node('span','event-time',`${clock(event.time)}  ·  ROW ${event.index}`));
    button.append(node('i','event-marker'),content);button.addEventListener('click',()=>{stop();setIndex(event.index);});$('event-list').append(button);
  }
  if(!state.data.events.length)$('event-list').append(node('div','event-empty','没有满足条件的变化事件'));
}
function renderMeta(){
  const d=state.data,m=d.meta;$('content').hidden=false;$('error').hidden=true;
  $('filename').textContent=m.name;$('session-name').textContent=m.session;document.title=`${m.name} · reBot 数据查看器`;
  $('stat-rows').textContent=m.rows.toLocaleString();$('stat-size').textContent=`${m.size_mb.toFixed(1)} MB · 双相机配对记录`;
  $('stat-duration').replaceChildren(document.createTextNode(fmt(m.duration)),node('small','',m.timed?'秒':'行'));
  $('stat-interval').textContent=m.timed?`常见行间隔 ${fmt(m.interval_ms)} ms`:'未保存时间戳，按行号浏览';
  $('stat-gap').replaceChildren(document.createTextNode(fmt(m.max_gap)),node('small','','秒'));
  $('stat-gap-count').textContent=m.gap_count?`${m.gap_count} 处超过100 ms的时间空档`:'未检出超过100 ms的空档';
  $('stat-health').textContent=!m.rows?'空 episode':m.nonfinite?'存在无效数值':'完整';
  $('stat-health').style.color=m.rows&&!m.nonfinite?'var(--teal)':'var(--danger)';
  $('stat-fields').textContent=`${m.fields.length} 个字段 · ${m.nonfinite} 个 NaN / Inf`;
  $('total-time').textContent=clock(m.duration);$('seek').max=Math.max(m.duration,.001);$('seek').step=m.timed?.001:1;
  $('row-input').max=Math.max(0,m.rows-1);$('file-path').textContent=m.path;$('file-path').title=m.path;
  $('timeline-ticks').replaceChildren(...Array.from({length:6},(_,i)=>node('span','',`${fmt(m.duration*i/5,1)}${m.timed?'s':''}`)));
  $('scope').replaceChildren(new Option('完整时间范围','all'));
  d.segments.forEach((s,i)=>$('scope').add(new Option(`连续段 ${i+1} · ${s.rows} 行`,String(i))));
  $('field-table').replaceChildren();for(const field of m.fields){const row=node('tr');row.append(node('td','',field.name),node('td','',`(${field.shape.join(', ')})`),node('td','',field.dtype==='object'?'JPEG · uint8[]':field.dtype));$('field-table').append(row);}
  for(const id of ['play','next','previous','seek','row-input','go-row','scope','speed'])$(id).disabled=!m.rows;
  renderEvents();buildCharts();if(m.rows)setIndex(0);else{state.index=0;state.time=0;updateSnapshot();clearImages('空 episode，没有保存的配对记录');drawAll();}
}
async function loadEpisode(id){
  const token=++state.load;stop();imageToken++;state.episode=id;$('error').hidden=true;$('filename').textContent='正在载入…';
  for(const button of document.querySelectorAll('.episode-button'))button.classList.toggle('active',Number(button.dataset.id)===id);
  try{
    const data=await request(`/api/data?episode=${id}`);if(token!==state.load)return;
    state.data=data;state.index=0;state.time=0;state.scope='all';state.gap=null;renderMeta();
  }catch(error){if(token!==state.load)return;$('content').hidden=true;$('error').textContent=`无法读取该文件：${error.message}`;$('error').hidden=false;$('filename').textContent='文件读取失败';}
}
async function init(){
  try{
    const episodes=await request('/api/episodes');$('file-count').textContent=episodes.length;
    for(const episode of episodes){
      const button=node('button','episode-button');button.dataset.id=episode.id;
      const name=node('span','episode-title'),icon=document.createElementNS('http://www.w3.org/2000/svg','svg'),use=document.createElementNS('http://www.w3.org/2000/svg','use');use.setAttribute('href','#icon-file');icon.append(use);name.append(icon,node('span','',episode.name));
      button.append(name,node('span','episode-session',episode.session));button.title=episode.path;
      button.addEventListener('click',()=>loadEpisode(episode.id));$('episodes').append(button);
    }
    if(!episodes.length)throw Error('没有可用的 episode');await loadEpisode(episodes[0].id);
  }catch(error){$('error').textContent=error.message;$('error').hidden=false;}
}
$('play').addEventListener('click',()=>{
  if(!state.data?.meta.rows)return;
  if(state.playing){stop();return;}
  if(state.index>=state.data.meta.rows-1&&!state.gap)setIndex(0);
  state.playing=true;state.lastTick=performance.now();$('play').querySelector('use').setAttribute('href','#icon-pause');$('play').setAttribute('aria-label','暂停');
});
$('previous').addEventListener('click',()=>{stop();setIndex(state.index-1,{announce:true});});
$('next').addEventListener('click',()=>{stop();setIndex(state.index+1,{announce:true});});
$('seek').addEventListener('input',e=>{stop();setTime(Number(e.target.value));});
$('go-row').addEventListener('click',()=>{stop();setIndex(Number($('row-input').value));});
$('row-input').addEventListener('keydown',e=>{if(e.key==='Enter')$('go-row').click();});
$('jump-gap').addEventListener('click',()=>{if(state.gap){stop();setIndex(state.gap.next);}});
$('metric').addEventListener('change',buildCharts);
$('scope').addEventListener('change',e=>{state.scope=e.target.value;drawAll();});
$('gripper-chart').addEventListener('click',chartClick);
for(const id of ['fields-button','fields-nav'])$(id).addEventListener('click',()=>{if(state.data)$('fields-dialog').showModal();});
$('close-fields').addEventListener('click',()=>$('fields-dialog').close());
$('fields-dialog').addEventListener('click',e=>{if(e.target===$('fields-dialog')){const r=e.target.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();}});
$('copy-path').addEventListener('click',async()=>{try{await navigator.clipboard.writeText(state.data.meta.path);toast('文件路径已复制');}catch{toast('路径：'+state.data.meta.path);}});
document.addEventListener('keydown',e=>{
  if(['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName)||$('fields-dialog').open)return;
  if(e.code==='Space'){e.preventDefault();$('play').click();}
  if(e.code==='ArrowLeft'){e.preventDefault();$('previous').click();}
  if(e.code==='ArrowRight'){e.preventDefault();$('next').click();}
});
let resizeTimer;window.addEventListener('resize',()=>{clearTimeout(resizeTimer);resizeTimer=setTimeout(drawAll,100);});
function tick(now){
  if(state.playing&&state.data){
    const seconds=(now-state.lastTick)/1000*Number($('speed').value);state.lastTick=now;
    let desired=state.time+seconds;
    const gap=gapAt(desired);
    if(gap&&$('skip-gaps').checked){desired=gap.end;toast(`已跳过 ${fmt(gap.duration)} 秒空档`);}
    if(desired>=state.data.meta.duration){setIndex(state.data.meta.rows-1);stop();}
    else if(gap&& !$('skip-gaps').checked){setTime(desired);}
    else{
      const index=nearest(desired);
      if(state.gap||index!==state.index)setIndex(index);
      // Keep a fractional playback clock between saved rows; never synthesize a frame.
      state.time=desired;$('seek').value=desired;$('current-time').textContent=clock(desired);drawTimeline();
    }
  }
  requestAnimationFrame(tick);
}
requestAnimationFrame(tick);init();
