const $=id=>document.getElementById(id);let S={},sel=null,imgs={static:new Image(),lidar:new Image()},lv=-1,sv=false;
const cv=$('map'),cx=cv.getContext('2d');
function css(n){return getComputedStyle(document.documentElement).getPropertyValue(n).trim()}
function bounds(){const m=S.maps&&(S.maps.static||S.maps.lidar);if(!m)return null;return{x0:m.ox,y0:m.oy,x1:m.ox+m.w*m.res,y1:m.oy+m.h*m.res}}
let T=null;
function layout(){const b=bounds();if(!b)return;const W=cv.parentElement.clientWidth,dpr=devicePixelRatio||1,asp=(b.y1-b.y0)/(b.x1-b.x0);
 const H=Math.round(W*asp);if(cv.width!==W*dpr||cv.height!==H*dpr){cv.width=W*dpr;cv.height=H*dpr;cv.style.height=H+'px'}
 T={b,s:cv.width/(b.x1-b.x0),dpr}}
const X=x=>(x-T.b.x0)*T.s, Y=y=>cv.height-(y-T.b.y0)*T.s;
function drawMap(m,img,alpha){if(!m||!img.complete||!img.naturalWidth)return;cx.globalAlpha=alpha;cx.imageSmoothingEnabled=false;
 cx.drawImage(img,X(m.ox),Y(m.oy+m.h*m.res),m.w*m.res*T.s,m.h*m.res*T.s);cx.globalAlpha=1}
function draw(){layout();if(!T)return;cx.fillStyle=css('--map');cx.fillRect(0,0,cv.width,cv.height);
 const M=S.maps||{};if($('lRef').checked)drawMap(M.static,imgs.static,$('lLid').checked&&M.lidar?0.35:1);
 if($('lLid').checked)drawMap(M.lidar,imgs.lidar,1);
 if($('lGrid').checked){cx.strokeStyle='rgba(120,140,160,.25)';cx.lineWidth=1;cx.fillStyle='rgba(120,140,160,.8)';cx.font=11*T.dpr+'px system-ui';
  for(let x=Math.ceil(T.b.x0);x<=T.b.x1;x++){cx.beginPath();cx.moveTo(X(x),0);cx.lineTo(X(x),cv.height);cx.stroke();if(x%2==0)cx.fillText(x,X(x)+2,cv.height-4)}
  for(let y=Math.ceil(T.b.y0);y<=T.b.y1;y++){cx.beginPath();cx.moveTo(0,Y(y));cx.lineTo(cv.width,Y(y));cx.stroke();if(y%2==0)cx.fillText(y,3,Y(y)-2)}}
 const d=T.dpr;
 if($('lScan').checked&&S.scan){cx.fillStyle='rgba(224,60,60,.9)';for(const p of S.scan)cx.fillRect(X(p[0])-1.5*d,Y(p[1])-1.5*d,3*d,3*d)}
 if($('lPath').checked&&S.path&&S.path.length>1){cx.strokeStyle=css('--acc');cx.lineWidth=2.5*d;cx.beginPath();S.path.forEach((p,i)=>i?cx.lineTo(X(p[0]),Y(p[1])):cx.moveTo(X(p[0]),Y(p[1])));cx.stroke()}
 const A=S.analysis||{};
 if($('lPlan').checked&&A.plan&&A.plan.length>1){cx.strokeStyle='#e0a81f';cx.setLineDash([8*d,5*d]);cx.lineWidth=2*d;cx.beginPath();A.plan.forEach((p,i)=>i?cx.lineTo(X(p[0]),Y(p[1])):cx.moveTo(X(p[0]),Y(p[1])));cx.stroke();cx.setLineDash([])}
 if(A.pred&&A.pred.length){cx.strokeStyle='#c93c3c';cx.setLineDash([3*d,4*d]);cx.lineWidth=2*d;cx.beginPath();const q=(A.risk&&A.risk[0])?A.risk[0]:null;if(q)cx.moveTo(X(q.x),Y(q.y));A.pred.forEach(p=>cx.lineTo(X(p[0]),Y(p[1])));cx.stroke();cx.setLineDash([])}
 for(const q of A.risk||[]){const col={'COLLISION RISK':'#c93c3c','IN MY PATH':'#e07a1f',NEAR:'#d4b400'}[q.level];if(col){cx.strokeStyle=col;cx.lineWidth=3*d;cx.beginPath();cx.arc(X(q.x),Y(q.y),15*d,0,7);cx.stroke()}}
 if(S.goal){star(X(S.goal.x),Y(S.goal.y),9*d,css('--acc2'))}
 if($('lLoc').checked)for(const l of S.locations||[]){pin(X(l.x),Y(l.y),l.name,d)}
 if($('lPeople').checked)for(const p of S.people||[]){const c={WALKING:'#2e9b57',RUNNING:'#e07a1f',STATIC:'#c93c3c'}[p.state]||'#7a8794';cx.fillStyle=c;cx.strokeStyle='#fff';cx.lineWidth=2*d;cx.beginPath();cx.arc(X(p.x),Y(p.y),7*d,0,7);cx.fill();cx.stroke();cx.fillStyle=css('--ink');cx.font='bold '+11*d+'px system-ui';cx.fillText('P'+p.id+' '+p.state.toLowerCase(),X(p.x)+10*d,Y(p.y)+4*d)}
 if(S.robot){const r=S.robot,x=X(r.x),y=Y(r.y);cx.save();cx.translate(x,y);cx.rotate(-r.yaw);cx.fillStyle=css('--acc');cx.strokeStyle='#fff';cx.lineWidth=2*d;cx.beginPath();cx.moveTo(13*d,0);cx.lineTo(-9*d,8*d);cx.lineTo(-5*d,0);cx.lineTo(-9*d,-8*d);cx.closePath();cx.fill();cx.stroke();cx.restore()}
 if(sel){cx.strokeStyle=css('--ink');cx.lineWidth=1.5*d;const x=X(sel.x),y=Y(sel.y);cx.beginPath();cx.arc(x,y,9*d,0,7);cx.moveTo(x-14*d,y);cx.lineTo(x+14*d,y);cx.moveTo(x,y-14*d);cx.lineTo(x,y+14*d);cx.stroke()}}
function star(x,y,r,c){cx.fillStyle=c;cx.beginPath();for(let i=0;i<10;i++){const a=i*Math.PI/5-Math.PI/2,R=i%2?r*.45:r;cx.lineTo(x+R*Math.cos(a),y+R*Math.sin(a))}cx.closePath();cx.fill()}
function pin(x,y,t,d){cx.fillStyle='#7a4be0';cx.strokeStyle='#fff';cx.lineWidth=2*d;cx.beginPath();cx.moveTo(x,y);cx.lineTo(x-6*d,y-14*d);cx.arc(x,y-17*d,7*d,2.2,.94,false);cx.closePath();cx.fill();cx.stroke();
 cx.font='bold '+11*d+'px system-ui';cx.fillStyle=css('--ink');cx.fillText(t,x+9*d,y-14*d)}
function w2(e){const r=cv.getBoundingClientRect(),px=(e.clientX-r.left)/r.width*cv.width,py=(e.clientY-r.top)/r.height*cv.height;return{x:px/T.s+T.b.x0,y:(cv.height-py)/T.s+T.b.y0}}
cv.addEventListener('mousemove',e=>{if(!T)return;const p=w2(e);$('hover').textContent=`x ${p.x.toFixed(2)}  y ${p.y.toFixed(2)} m`});
cv.addEventListener('click',e=>{if(!T)return;sel=w2(e);let near=null;for(const l of S.locations||[]){if(Math.hypot(l.x-sel.x,l.y-sel.y)<0.25)near=l}
 $('selInfo').textContent=near?`Saved place: ${near.name} (${near.category}) at ${near.x}, ${near.y}`:`Selected (${sel.x.toFixed(2)}, ${sel.y.toFixed(2)}) m`;draw()});
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)});return r.json()}
$('bAdd').onclick=async()=>{if(!sel)return alert('Click the map first');const n=$('locName').value.trim();if(!n)return alert('Give the place a name');await post('/api/locations',{name:n,category:$('locCat').value,x:sel.x,y:sel.y});$('locName').value=''};
$('bGo').onclick=()=>{if(!sel)return alert('Click the map first');post('/api/goto',sel)};
$('bSurvey').onclick=()=>post('/api/cmd',{cmd:'survey_start'});$('bStop').onclick=()=>post('/api/cmd',{cmd:'survey_stop'});
$('bSay').onclick=()=>{const t=$('sayBox').value.trim();if(t){post('/api/say',{text:t});$('sayBox').value=''}};$('sayBox').onkeydown=e=>{if(e.key==='Enter')$('bSay').click()};$('bFollow').onclick=()=>post('/api/cmd',{cmd:'follow'});$('bHome').onclick=()=>post('/api/cmd',{cmd:'home'});
$('bSave').onclick=async()=>{const r=await post('/api/cmd',{cmd:'save_map'});alert('Saved: '+(r.result||''))};
$('bReset').onclick=()=>{if(confirm('Clear the lidar map?'))post('/api/cmd',{cmd:'reset_map'})};
document.querySelectorAll('.tools input').forEach(i=>i.onchange=draw);
function kpi(l,v,s){return`<div class="kpi"><div class="l">${l}</div><div class="v">${v}</div><div class="s">${s||''}</div></div>`}
const f=(v,n=2)=>v==null||isNaN(v)?'–':(+v).toFixed(n);
function render(){const k=S.kpi||{},r=S.robot,sv=S.survey||{};
 $('kpis').innerHTML=kpi('Robot position',r?`${f(r.x)}, ${f(r.y)}`:'–','heading '+(r?Math.round(r.yaw*180/Math.PI)+'°':'–'))+
 kpi('Room coverage',k.coverage==null?'–':Math.round(k.coverage*100)+'%',`${k.scans||0} lidar scans`)+
 kpi('Map accuracy',k.occ_precision==null?'–':Math.round(k.occ_precision*100)+'% / '+Math.round(k.occ_recall*100)+'%','wall precision / recall')+
 kpi('Goals sent / reached',`${k.goals||0} / ${k.reached||0}`,k.last_error!=null?`last: ${f(k.last_error)} m in ${f(k.last_time,1)} s`:'')+
 kpi('People',(S.people||[]).length,(S.people||[]).filter(p=>p.state==='STATIC').length+' static')+
 kpi('Camera FPS',`${f(k.fps_overhead,1)} / ${f(k.fps_pano,1)}`,'external / 360');
 const ok=S.server_t&&S.alive;$('cLink').className='chip '+(S.alive?'live':'off');$('cLink').innerHTML='ros link <b>'+(S.alive?'live':'waiting')+'</b>';
 $('cCtl').textContent=S.controller||'–';$('cSur').textContent=sv.state?`${sv.state} ${sv.state==='idle'?'':sv.idx+'/'+sv.total}`:'idle';
 $('fpsO').textContent=f(k.fps_overhead,1)+' fps';$('fpsP').textContent=f(k.fps_pano,1)+' fps';
 $('radarV').textContent=k.radar_range>0?f(k.radar_range,1)+' m':'none';$('radarS').textContent=k.radar_range>0?'range from person height in 360° view':'no person in view';
 renderAnalysis();
 $('tbPeople').innerHTML=(S.people||[]).map(p=>`<tr><td>${p.id}</td><td><span class="tag ${p.state}">${p.state}</span></td><td class=n>${f(p.x)}</td><td class=n>${f(p.y)}</td><td class=n>${f(p.speed)} m/s</td></tr>`).join('')||'<tr><td colspan=5 class=pill>nobody tracked</td></tr>';
 $('tbDet').innerHTML=(S.det360||[]).map(d=>`<tr><td class=n>${f(d.bearing_deg,0)}°</td><td class=n>${f(d.range_m,1)} m</td><td class=n>${f(d.conf)}</td></tr>`).join('')||'<tr><td colspan=3 class=pill>no person in 360° view</td></tr>';
 $('tbLoc').innerHTML=(S.locations||[]).map(l=>`<tr><td>${l.name}</td><td>${l.category}</td><td class=n>${l.x}, ${l.y}</td><td><button onclick="post('/api/goto',{x:${l.x},y:${l.y}})">Go</button> <button onclick="fetch('/api/locations/${l.id}',{method:'DELETE'})">✕</button></td></tr>`).join('')||'<tr><td colspan=4 class=pill>No places yet. Click the map, name it, press “Mark place”.</td></tr>';
 $('events').innerHTML=(S.events||[]).slice().reverse().map(e=>`${e.t}  ${e.msg}`).join('<br>');
 const M=S.maps||{};if(M.static&&!sv0){imgs.static.src='/map/static.png';sv0=true}
 if(M.lidar&&M.lidar_ver!==lv){lv=M.lidar_ver;imgs.lidar.src='/map/lidar.png?v='+lv}}
let sv0=false;
async function poll(){try{const r=await fetch('/state.json');S=await r.json();render();draw()}catch(e){S.alive=false}setTimeout(poll,300)}
imgs.static.onload=draw;imgs.lidar.onload=draw;addEventListener('resize',draw);poll();
async function trials(){try{const j=await (await fetch('/api/trials')).json();if(!j.rows)return;
 $('trials').innerHTML='<table><thead><tr><th>Controller</th><th>Planner</th><th>n</th><th>Success</th><th>Time (s)</th><th>Final err (m)</th><th>Cross-track RMS (m)</th></tr></thead><tbody>'+j.rows.map(r=>`<tr><td>${r.controller}</td><td>${r.planner}</td><td>${r.n}</td><td>${Math.round(r.success*100)}%</td><td class=n>${f(r.time_mean,1)} ± ${f(r.time_std,1)}</td><td class=n>${f(r.err_mean,3)} ± ${f(r.err_std,3)}</td><td class=n>${f(r.xte_mean,3)} ± ${f(r.xte_std,3)}</td></tr>`).join('')+'</tbody></table>'+(j.plots||[]).map(p=>`<img class=feed style="margin-top:8px" src="/files/${p}">`).join('')}catch(e){}}
trials();setInterval(trials,20000);

function live(){document.querySelectorAll('img[data-live]').forEach(im=>{const n=im.dataset.live;const go=()=>{const t=new Image();t.onload=()=>{im.src=t.src;setTimeout(go,120)};t.onerror=()=>setTimeout(go,800);t.src='/snap/'+n+'.jpg?'+Date.now()};go()})}live();

const LV={'COLLISION RISK':'#c93c3c','IN MY PATH':'#e07a1f',NEAR:'#d4b400',CLEAR:'#2e9b57'};
function renderAnalysis(){const A=S.analysis;if(!A)return;const r=A.risk||[],worst=r.reduce((m,q)=>Object.keys(LV).indexOf(q.level)<Object.keys(LV).indexOf(m)?q.level:m,'CLEAR');
 $('anTag').textContent=worst;$('anTag').style.color=LV[worst];
 const loco={wheel:'wheels (flat ground, fast)',walk:'walking legs (stairs / rough)',crawl:'lying crawl on wheels (low gate)',rl:'DeepRobotics SDK RL walking policy (physics)'}[A.loco]||A.loco;
 const known=A.cells?Math.round(100*A.known/A.cells):0;
 let h=`<table><tbody><tr><td>Brain mode</td><td><b>${A.mode}</b>${A.busy?' (navigating)':''}</td></tr>
 <tr><td>Goal</td><td>${A.goal?f(A.goal[0])+', '+f(A.goal[1]):'none'}</td></tr>
 <tr><td>Floor / height</td><td>${A.floor?'first':'ground'} floor, z ${f(A.z)} m</td></tr>
 <tr><td>Locomotion</td><td>${loco}</td></tr><tr><td>Posture</td><td class=n>${A.posture||'–'}</td></tr>
 <tr><td>Speed</td><td>${f(A.speed)} m/s</td></tr>
 <tr><td>Map known</td><td>${known}% of grid, ${A.occ} obstacle cells</td></tr>
 <tr><td>Nav plan</td><td>${A.plan&&A.plan.length?A.plan.length+' waypoints (dashed yellow)':'no plan'}</td></tr></tbody></table>`;
 const H=S.health||{};if(H.battery!=null){const bc=H.battery_state=='ok'?'#3fb950':H.battery_state=='low'?'#d29922':'#f85149';
 h+=`<h2 style="margin-top:12px">Safety guardian</h2><table><tbody><tr><td>Battery (sim)</td><td style="color:${bc};font-weight:600">${f(H.battery,0)}% ${H.battery_state}</td></tr>
 <tr><td>Fall monitor</td><td>${H.fall=='ok'?'upright':'<b style="color:#f85149">'+H.fall+'</b>'}, tilt ${f(H.tilt_deg,1)}°</td></tr>
 <tr><td>Clearance</td><td>front ${f(H.front_clear)} m, rear ${f(H.rear_clear)} m</td></tr>
 <tr><td>Guard action</td><td>${H.guard||'none'}${H.stucks_last_min?' · stuck '+H.stucks_last_min+'× (1 min)':''}</td></tr></tbody></table>`;
 const E=S.guard_events||[];if(E.length)h+='<div class=pill>'+E.slice().reverse().map(e=>`${e.t} <b>${e.event}</b>: ${e.text}`).join('<br>')+'</div>';}
 h+='<h2 style="margin-top:12px">Humans: detected, in my path?</h2>';
 h+=r.length?'<table><thead><tr><th>Who</th><th>Dist</th><th>Bearing</th><th>Gap to path</th><th>Status</th></tr></thead><tbody>'+r.map(q=>`<tr><td>P${q.id%100}${q.id>=100?' (cam)':''}</td><td class=n>${f(q.dist,1)} m</td><td class=n>${q.bearing}°</td><td class=n>${q.path_gap==null?'–':f(q.path_gap,1)+' m'}</td><td style="color:${LV[q.level]};font-weight:600">${q.level}</td></tr><tr><td colspan=5 class=pill>→ ${q.action} Speed ${f(q.speed)} m/s${q.closing>0.1?', approaching':''}.</td></tr>`).join('')+'</tbody></table>':'<div class=pill>nobody detected</div>';
 h+=`<h2 style="margin-top:12px">If something unprogrammed happens</h2><div class=pill>1. Safety guardian: collision stop / slow, fall detect + SDK stand-up, stuck back-off + re-plan, battery return-home.<br>2. Known command: run the matching behaviour.<br>3. Unknown request or situation: asked the local AI planner (Qwen), ${A.asked} so far. Its reply is checked against allowed commands and the room bounds before use.<br>4. AI offline: the robot says so and holds still.<br>Last reply: <i>${A.ai_reply||'–'}</i></div>`;
 $('anBox').innerHTML=h}
