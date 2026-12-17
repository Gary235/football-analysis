/* FootballVision wall: ONE UI for every clip. Run data comes from <run>/wall.json (server decides which runs exist).
   The native <video controls> is the clock; the 2D plot / lazy 3D view follow it (events + requestAnimationFrame while playing).
   Local viewer only (mode.json says so): UPLOAD modal and the guided CALIBRATE flow. The public server has no /api at all. */
(function(){
"use strict";
var $=function(s){return document.querySelector(s)};
var reduce=window.matchMedia&&matchMedia("(prefers-reduced-motion: reduce)").matches;
var CY="#5ff2ff",WH="#eaffff",AM="#ffb627",RD="#ff5a4d",TEAMS={0:"team A",1:"team B","-2":"ref/GK/other","-1":"unknown"};
/* ---------- state ---------- */
var vid=$("#vid"),cv=$("#plot"),ctx=cv.getContext("2d"),box3=$("#box3d");
var linesOn=false,gtOn=false,D=null,run=null,sel=null,view="2d",fake=null,trailCache={},listeners=[],selListeners=[],mod3=null,G={s:1,ox:0,oy:0};
var API=null,LM=null,ST=null; /* local API info, landmarks, calibration status of the current run */
var WALL=window.WALL={vid:vid,onFrame:function(f){listeners.push(f)},onSelect:function(f){selListeners.push(f)},sample:sample,time:now,
  get data(){return D},get sel(){return sel},select:select,get view(){return view},
  plotPos:function(id){var o=posAt(now(),id);if(!o)return null;var p=toPx(o[2],o[3]),r=cv.getBoundingClientRect(),k=r.width/cv.width;return[r.left+p[0]*k,r.top+p[1]*k]}};
function hp(){var o={};location.hash.replace(/^#/,"").split(/[&,]/).forEach(function(kv){var a=kv.split("=");if(a[0])o[a[0]]=a.length>1?decodeURIComponent(a[1]):"1"});return o}
function setHash(){var o=hp();o.run=run;o.view=view;if(sel)o.sel=sel.id;else delete o.sel;
  try{history.replaceState(null,"","#"+Object.keys(o).map(function(k){return k+"="+encodeURIComponent(o[k])}).join("&"))}catch(e){}}
function now(){return fake!==null?fake:(vid.currentTime||0)}
/* ---------- geometry (plot letterboxed inside a fixed 16:10 box) ---------- */
function toPx(x,y){return D.calibrated?[G.ox+(x+3)*G.s,G.oy+(y+3)*G.s]:[G.ox+x*G.s,G.oy+y*G.s]}
function fit(){var b=cv.parentElement,w=b.clientWidth||300,h=b.clientHeight||Math.round(w/1.6);cv.width=Math.round(w*devicePixelRatio);cv.height=Math.round(h*devicePixelRatio);if(!D)return;
  var W=cv.width,H=cv.height,aw=D.calibrated?D.length_m+6:D.w,ah=D.calibrated?D.width_m+6:D.h;G.s=Math.min(W/aw,H/ah);G.ox=(W-aw*G.s)/2;G.oy=(H-ah*G.s)/2}
function pitchPath(c,map){var L=D.length_m,Wd=D.width_m,cy=Wd/2;c.beginPath();function ln(a,b){var p=map(a[0],a[1]),q=map(b[0],b[1]);c.moveTo(p[0],p[1]);c.lineTo(q[0],q[1])}
  ln([0,0],[L,0]);ln([L,0],[L,Wd]);ln([L,Wd],[0,Wd]);ln([0,Wd],[0,0]);ln([L/2,0],[L/2,Wd]);
  [[0,1],[L,-1]].forEach(function(e){var x=e[0],s=e[1];[[16.5,20.16],[5.5,9.16]].forEach(function(b){ln([x,cy-b[1]],[x+s*b[0],cy-b[1]]);ln([x+s*b[0],cy-b[1]],[x+s*b[0],cy+b[1]]);ln([x+s*b[0],cy+b[1]],[x,cy+b[1]])})});
  var prev;for(var i=0;i<=48;i++){var a=i/48*Math.PI*2,pt=[L/2+9.15*Math.cos(a),cy+9.15*Math.sin(a)];if(i)ln(prev,pt);prev=pt}c.stroke()}
/* ---------- calibration status + reprojected pitch lines ---------- */
function calIdx(t){return Math.min(D.n-1,Math.max(0,Math.round(t*D.fps)))}
function calConf(t){return D.cal?(D.cal.conf[calIdx(t)]||0):(D.calibrated?1:0)}
function pitchPolys(L,W){L=L||D.length_m;W=W||D.width_m;var cy=W/2,P=[[[0,0],[L,0],[L,W],[0,W],[0,0]],[[L/2,0],[L/2,W]]];
  [[0,1],[L,-1]].forEach(function(e){var x=e[0],s=e[1];[[16.5,20.16],[5.5,9.16]].forEach(function(b){P.push([[x,cy-b[1]],[x+s*b[0],cy-b[1]],[x+s*b[0],cy+b[1]],[x,cy+b[1]]])});
    var a=Math.acos(5.5/9.15),arc=[];for(var i=0;i<=24;i++){var t=-a+2*a*i/24;arc.push([x+s*(11+9.15*Math.cos(t)),cy+9.15*Math.sin(t)])}P.push(arc)});
  var c=[];for(var i=0;i<=48;i++){var t=i/48*Math.PI*2;c.push([L/2+9.15*Math.cos(t),cy+9.15*Math.sin(t)])}P.push(c);return P}
function proj(H,X,Y){var q=H[6]*X+H[7]*Y+H[8];if(q<=1e-9)return null;return[(H[0]*X+H[1]*Y+H[2])/q,(H[3]*X+H[4]*Y+H[5])/q]}
function drawLines(g,H,k,w,h,col){g.strokeStyle=col||AM;g.lineWidth=2;g.shadowColor=col||AM;g.shadowBlur=reduce?0:6;
  pitchPolys().forEach(function(poly){g.beginPath();var pen=false;poly.forEach(function(p){var q=proj(H,p[0],p[1]);if(!q||Math.abs(q[0]*k)>5*w||Math.abs(q[1]*k)>5*h){pen=false;return}
    pen?g.lineTo(q[0]*k,q[1]*k):g.moveTo(q[0]*k,q[1]*k);pen=true});g.stroke()});g.shadowBlur=0}
function drawCalOverlay(t){var c=$("#calov");var w=c.clientWidth,h=c.clientHeight;if(c.width!==w||c.height!==h){c.width=w;c.height=h}var g=c.getContext("2d");g.clearRect(0,0,w,h);
  if(!linesOn||!D||!D.cal)return;var H=D.cal.H[calIdx(t)];if(!H||calConf(t)<D.cal.gate){g.fillStyle=RD;g.font="14px monospace";g.fillText("NO CALIBRATION AT THIS FRAME (confidence "+calConf(t).toFixed(2)+")",10,40);return}
  drawLines(g,H,w/D.w,w,h)}
function calStatus(t){if(!D)return;var lc=$("#lamp-conf");if(!D.cal){lc.hidden=true;return}lc.hidden=false;var c=calConf(t);
  lamp(lc,c>=D.cal.gate?"ok":"bad","FRAME CONF "+c.toFixed(2)+(c>=D.cal.gate?"":" N/A"))}
/* ---------- interpolated sampling ---------- */
function sample(t){if(!D)return[];var kf=Math.max(0,t*D.fps),i=Math.min(D.n-1,Math.floor(kf)),w=Math.min(1,kf-i),A=D.frames[i]||[],B=D.frames[Math.min(D.n-1,i+1)]||[];
  if(w<=0||i>=D.n-1)return A;var m={};B.forEach(function(o){m[o[0]+":"+(o[1]===-9?"b":"p")]=o});
  var inA={};var out=A.map(function(a){var k=a[0]+":"+(a[1]===-9?"b":"p"),b=m[k];inA[k]=1;return b?[a[0],a[1],a[2]+(b[2]-a[2])*w,a[3]+(b[3]-a[3])*w]:a});
  if(w>=.5)B.forEach(function(b){if(!inA[b[0]+":"+(b[1]===-9?"b":"p")])out.push(b)}); /* objects that appear mid-interval show from the halfway point */
  return out}
function posAt(t,id){var s=sample(t);for(var i=0;i<s.length;i++)if(s[i][0]===id&&((id===-1)===(s[i][1]===-9)))return s[i];return null}
function speedNow(id,t){if(!D.calibrated)return null;var a=posAt(Math.max(0,t-.5),id),b=posAt(t+.5,id);if(!a||!b)return null;return Math.hypot(b[2]-a[2],b[3]-a[3])/(Math.min(t+.5,D.n/D.fps)-Math.max(0,t-.5))}
function trailFor(id){if(trailCache[id])return trailCache[id];var o=[];for(var i=0;i<D.n;i++){var f=D.frames[i];for(var j=0;j<f.length;j++)if(f[j][0]===id&&((id===-1)===(f[j][1]===-9))){o.push([i/D.fps,f[j][2],f[j][3]]);break}}return trailCache[id]=o}
/* ---------- 2D draw ---------- */
var cur=-1;
function draw(force){if(!D)return;var t=now();if(!force&&t===cur)return;cur=t;
  var W=cv.width,H=cv.height;ctx.clearRect(0,0,W,H);ctx.fillStyle="#000";ctx.fillRect(0,0,W,H);
  ctx.lineWidth=Math.max(1,W/700);ctx.strokeStyle=CY;ctx.shadowColor=CY;ctx.shadowBlur=reduce?0:8;
  if(D.calibrated)pitchPath(ctx,toPx);else ctx.strokeRect(G.ox+1,G.oy+1,D.w*G.s-2,D.h*G.s-2);
  var fr=sample(t),r=Math.max(3,W/110);
  if(gtOn&&D.gt){var gi=Math.min(D.n-1,Math.max(0,Math.round(t*D.fps))),gf=D.gt[gi]||[];ctx.lineWidth=Math.max(1,W/500);
    gf.forEach(function(o){var p=toPx(o[2],o[3]);ctx.beginPath();ctx.strokeStyle=o[1]===-2?AM:(o[1]===-9?RD:WH);ctx.shadowBlur=0;var k=o[1]===-9?r*1.1:r*.8;
      ctx.moveTo(p[0]-k,p[1]-k);ctx.lineTo(p[0]+k,p[1]+k);ctx.moveTo(p[0]+k,p[1]-k);ctx.lineTo(p[0]-k,p[1]+k);ctx.stroke()});
    ctx.lineWidth=Math.max(1,W/700);ctx.strokeStyle=CY;ctx.shadowBlur=reduce?0:8}
  if(sel){var tr=trailFor(sel.id).filter(function(p){return p[0]<=t&&p[0]>=t-5});ctx.beginPath();ctx.strokeStyle=AM;ctx.shadowColor=AM;
    tr.forEach(function(p,i){var q=toPx(p[1],p[2]);i?ctx.lineTo(q[0],q[1]):ctx.moveTo(q[0],q[1])});ctx.stroke();ctx.strokeStyle=CY;ctx.shadowColor=CY}
  fr.forEach(function(o){var p=toPx(o[2],o[3]);if(isNaN(p[0]))return;ctx.beginPath();
    if(o[1]===-9){ctx.strokeStyle=AM;ctx.shadowColor=AM;ctx.arc(p[0],p[1],r*.7,0,7);ctx.stroke();ctx.strokeStyle=CY;ctx.shadowColor=CY}
    else if(o[1]===0){ctx.fillStyle=CY;ctx.arc(p[0],p[1],r,0,7);ctx.fill()}
    else if(o[1]===1){ctx.strokeStyle=WH;ctx.rect(p[0]-r,p[1]-r,2*r,2*r);ctx.stroke();ctx.strokeStyle=CY}
    else{ctx.strokeStyle=AM;ctx.moveTo(p[0],p[1]-r*1.3);ctx.lineTo(p[0]+r*1.3,p[1]);ctx.lineTo(p[0],p[1]+r*1.3);ctx.lineTo(p[0]-r*1.3,p[1]);ctx.closePath();ctx.stroke();ctx.strokeStyle=CY}
    if(sel&&o[0]===sel.id&&((sel.id===-1)===(o[1]===-9))){ctx.strokeStyle=AM;ctx.shadowColor=AM;ctx.lineWidth=ctx.lineWidth*1.6;
      ctx.beginPath();ctx.arc(p[0],p[1],r*2.4,0,7);ctx.stroke();ctx.beginPath();ctx.arc(p[0],p[1],r*3.2,0,7);ctx.stroke();ctx.lineWidth=Math.max(1,W/700);ctx.strokeStyle=CY;ctx.shadowColor=CY}});
  if(D.cal&&calConf(t)<D.cal.gate){ctx.shadowBlur=0;ctx.fillStyle=RD;ctx.font=Math.round(W/38)+"px monospace";ctx.fillText("N/A  LOW CALIBRATION CONFIDENCE ("+calConf(t).toFixed(2)+")",W*.04,H*.5)}
  ctx.shadowBlur=0;ctx.fillStyle=CY;ctx.font=Math.round(W/60)+"px monospace";
  var n=fr.filter(function(o){return o[1]!==-9}).length,mm=Math.floor(t/60),ss=Math.floor(t%60);
  ctx.fillText((D.calibrated?"PITCH 105x68 M":"SENSOR PLANE PX")+"  PLAYERS "+n+"  "+(mm<10?"0":"")+mm+":"+(ss<10?"0":"")+ss+(gtOn&&D.gt?"  X = GROUND TRUTH":""),10,H-10);renderInfoLive(t)}
function pick2d(ev){var rect=cv.getBoundingClientRect(),k=cv.width/rect.width,x=(ev.clientX-rect.left)*k,y=(ev.clientY-rect.top)*k;
  var fr=sample(now()),best=null,bd=Math.max(cv.width/28,(ev.pointerType==="touch"?30:18)*devicePixelRatio);
  fr.forEach(function(o){var p=toPx(o[2],o[3]),d=Math.hypot(p[0]-x,p[1]-y);if(o[1]===-9)d*=.6; /* ball is small: favour it */ if(d<bd){bd=d;best=o}});
  select(best?{id:best[0]}:null)}
cv.addEventListener("pointerup",pick2d);
/* ---------- selection / fixed info panel (constant size whether empty or filled) ---------- */
function select(s){sel=s;setHash();renderInfo();selListeners.forEach(function(f){f(sel)});cur=-1;draw(true)}
function fmt(v,d){return v===null||v===undefined?"n/a":(+v).toFixed(d)}
function renderInfo(){var st=sel&&D?D.players[String(sel.id)]:null;if(sel&&!st)sel=null;
  $("#info-close").disabled=!sel;$("#info-empty").hidden=!!sel;
  if(!sel){$("#info-title").textContent="NO SELECTION";$("#info-dl").innerHTML="";$("#info-note").textContent="";drawMini(now());return}
  var ball=sel.id===-1,cal=D.calibrated;
  $("#info-title").textContent=ball?"BALL":"PLAYER TRACK #"+sel.id;
  var rows=[["Kind",ball?"ball":"player track"],["Team",ball?"n/a":(TEAMS[st.team]||st.team)],["Jersey","n/a"],
   ["On screen",fmt(st.last_s-st.first_s,1)+" s <span class=est>("+Math.round(st.measured_fraction*100)+"% measured)</span>"]];
  if(cal&&st.distance_m!==null)rows.push(["Distance","<span class=est>EST</span> "+fmt(st.distance_m,1)+" m"],["Avg / max","<span class=est>EST</span> "+fmt(st.avg_speed_ms,1)+" / "+fmt(st.max_speed_ms,1)+" m/s"]);
  else rows.push(["Distance","n/a <span class=est>("+(cal?"too few samples":"no pitch calibration")+")</span>"]);
  rows.push(["Position","<span id=i-pos></span>"],["Speed now","<span id=i-spd></span>"]);
  $("#info-dl").innerHTML=rows.map(function(r){return"<dt>"+r[0]+"</dt><dd>"+r[1]+"</dd>"}).join("");
  $("#info-note").textContent=cal?"Heat = time spent, amber = path. A track is not a player: ID switches split players, so distances are lower bounds.":"Uncalibrated: path in image pixels; no metres, no speeds.";
  renderInfoLive(now())}
function renderInfoLive(t){if(!sel||!D)return;var p=posAt(t,sel.id),a=$("#i-pos"),b=$("#i-spd");if(!a)return;
  a.textContent=p?(D.calibrated?"x "+p[2].toFixed(1)+" m, y "+p[3].toFixed(1)+" m":"px "+Math.round(p[2])+", "+Math.round(p[3])):"not visible";
  var v=speedNow(sel.id,t);b.innerHTML=v===null?"n/a":(v*1).toFixed(1)+" m/s"+(sel.id===-1?" <span class=est>unreliable</span>":"");drawMini(t)}
function drawMini(t){var c=$("#mini"),g=c.getContext("2d"),W=c.width,H=c.height;g.clearRect(0,0,W,H);g.fillStyle="#000";g.fillRect(0,0,W,H);if(!D)return;
  var st=sel?D.players[String(sel.id)]:null,cal=D.calibrated,asp=cal?(D.length_m+6)/(D.width_m+6):D.w/D.h,pw=Math.min(W,H*asp),ph=pw/asp;g.save();g.translate((W-pw)/2,(H-ph)/2);
  var map=cal?function(x,y){var s=pw/(D.length_m+6);return[(x+3)*s,(y+3)*s]}:function(x,y){return[x/D.w*pw,y/D.h*ph]};
  if(st&&cal&&st.heat){var nx=st.heat[0].length,ny=st.heat.length,mx=1;st.heat.forEach(function(r){r.forEach(function(v){mx=Math.max(mx,v)})});
    for(var j=0;j<ny;j++)for(var i=0;i<nx;i++){var v=st.heat[j][i];if(!v)continue;var a=map(i/nx*D.length_m,j/ny*D.width_m),b=map((i+1)/nx*D.length_m,(j+1)/ny*D.width_m);g.fillStyle="rgba(95,242,255,"+(.12+.6*v/mx)+")";g.fillRect(a[0],a[1],b[0]-a[0],b[1]-a[1])}}
  g.lineWidth=1.2;g.strokeStyle=st?CY:"#0f5a64";if(cal)pitchPath(g,map);else g.strokeRect(.5,.5,pw-1,ph-1);
  if(st){var tr=trailFor(sel.id);g.beginPath();g.strokeStyle=AM;tr.forEach(function(p,i){var q=map(p[1],p[2]);i?g.lineTo(q[0],q[1]):g.moveTo(q[0],q[1])});g.stroke();
    var p=posAt(t,sel.id);if(p){var q=map(p[2],p[3]);g.strokeStyle=WH;g.lineWidth=2;g.beginPath();g.arc(q[0],q[1],6,0,7);g.stroke()}}g.restore()}
$("#info-close").addEventListener("click",function(){select(null)});
/* ---------- clock: the native video controls drive everything ---------- */
function tick(){draw();drawCalOverlay(now());calStatus(now());listeners.forEach(function(f){f(now())})}
var raf=0;function frameLoop(){raf=0;tick();if(!vid.paused&&!vid.ended)raf=requestAnimationFrame(frameLoop)}
function kick(){if(!raf)raf=requestAnimationFrame(frameLoop)}
["play","playing","pause","seeking","seeked","timeupdate","loadeddata","loadedmetadata","ratechange","ended"].forEach(function(e){vid.addEventListener(e,kick)});
/* ---------- view (2D/3D) shared state ---------- */
function setView(v,quiet){view=v;document.querySelectorAll("[data-view]").forEach(function(b){b.setAttribute("aria-pressed",String(b.getAttribute("data-view")===v))});
  cv.hidden=v!=="2d";box3.hidden=v!=="3d";if(!quiet)setHash();
  if(v==="3d"){if(!mod3)mod3=import("./scene3d.js").then(function(m){m.start(box3,WALL,reduce);return m}).catch(function(e){box3.textContent="3D unavailable: "+e.message})}
  else{fit();draw(true)}}
$("#k-lines").addEventListener("click",function(){linesOn=!linesOn;this.setAttribute("aria-pressed",String(linesOn));drawCalOverlay(now())});
$("#k-gt").addEventListener("click",function(){gtOn=!gtOn;this.setAttribute("aria-pressed",String(gtOn));cur=-1;draw(true)});
document.querySelectorAll("[data-view]").forEach(function(b){b.addEventListener("click",function(){setView(b.getAttribute("data-view"))})});
addEventListener("resize",function(){fit();draw(true)});
/* ---------- helpers ---------- */
function esc(s){return String(s==null?"":s).replace(/[&<>"']/g,function(c){return{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]})}
function dur(s){if(s==null||!isFinite(s))return"--";s=Math.max(0,Math.round(s));var h=Math.floor(s/3600),m=Math.floor(s%3600/60),x=s%60;return(h?h+"h ":"")+(h||m?m+"m ":"")+x+"s"}
function mb(b){return(b/1048576).toFixed(b<1048576*10?1:0)}
function pct(f){return Math.round((f||0)*100)+" %"}
function postJSON(u,o){return fetch(u,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(o)}).then(function(r){return r.json().catch(function(){return{error:"HTTP "+r.status}})})}
function getJSON(u){return fetch(u,{cache:"no-cache"}).then(function(r){return r.json()})}
function meter(el,p,label,cls){el.hidden=false;el.className="meter"+(cls?" "+cls:"");el.setAttribute("aria-valuenow",Math.round(p));el.querySelector("i").style.setProperty("--p",p+"%");el.querySelector("span").textContent=label}
function lamp(el,cls,text){el.className="lamp "+cls;el.querySelector("b").textContent=text}
function badge(el,n){el.hidden=!n;el.textContent=n}
/* ============ guided click calibration (local viewer only) ============ */
var C={frame:0,t:0,pairs:[],pend:null,H:null,q:null,img:null,hint:null,drag:-1,down:null,stretch:null,seq:0,timer:0,applying:false,k:1};
var calCv=$("#calcanvas"),calG=calCv.getContext("2d"),pcv=$("#calpitch"),pg=pcv.getContext("2d"),loupe=$("#loupe"),lg=loupe.getContext("2d");
var PL=105,PW=68,PM=4; /* pitch diagram: pitch metres + margin */
function pMap(x,y){var s=Math.min(pcv.width/(PL+2*PM),pcv.height/(PW+2*PM));return[(x+PM)*s,(y+PM)*s]}
function pUnmap(px,py){var s=Math.min(pcv.width/(PL+2*PM),pcv.height/(PW+2*PM));return[px/s-PM,py/s-PM]}
function stretchAt(t){if(!ST)return null;for(var i=0;i<ST.stretches.length;i++){var s=ST.stretches[i];if(t>=s.from_s-1e-6&&t<s.to_s)return s}return null}
function openStretches(){return ST?ST.stretches.filter(function(s){return s.open}):[]}
function confRange(a,b){if(!D)return 0;if(!D.cal)return D.calibrated?1:0;var i0=Math.max(0,Math.floor(a*D.fps)),i1=Math.min(D.n,Math.ceil(b*D.fps)),n=0,ok=0;
  for(var i=i0;i<i1;i++){n++;if(D.cal.conf[i]>=D.cal.gate)ok++}return n?ok/n:0}
function loadStatus(){if(!API||!run)return Promise.resolve(null);var r=run;return getJSON("api/runs/"+encodeURIComponent(r)+"/shots").then(function(s){if(r!==run)return null;ST=s;
  var n=s.has_video===false?0:s.open_stretches;badge($("#cal-badge"),n);$("#k-cal").title=n?n+" uncalibrated stretch(es) left: calibrate the pitch on the current frame":"Calibrate the pitch on the current frame";return s}).catch(function(){ST=null;return null})}
function stretchText(){var t=C.t,s=stretchAt(t),reach=ST&&ST.manual_reach_s,el=$("#cal-stretch"),txt;
  if(s){var len=s.to_s-s.from_s,need=reach?Math.max(0,Math.ceil(len/(2*reach))-1):0;
    txt="Frame "+C.frame+" ("+t.toFixed(1)+" s) is in an UNCALIBRATED stretch "+s.from_s.toFixed(1)+"-"+s.to_s.toFixed(1)+" s. "+
      (reach?"The camera moves, so one calibration here covers only about +-"+reach+" s ("+Math.max(s.from_s,t-reach).toFixed(1)+"-"+Math.min(s.to_s,t+reach).toFixed(1)+" s)"+(need?": this stretch needs about "+need+" more after this one.":"."):"Static camera: one calibration covers the whole stretch.")+
      (s.likely_closeup?" Few players were tracked here: probably a close-up or replay with no usable lines.":"")}
  else txt="Frame "+C.frame+" ("+t.toFixed(1)+" s): "+(D.cal||D.calibrated?"automatic calibration "+(calConf(t)>=(D.cal?D.cal.gate:.5)?"is OK here (confidence "+calConf(t).toFixed(2)+"); a click calibration is used wherever it is more confident.":"is below the gate here."):"this clip has no calibration yet.")+(reach?" One calibration covers about +-"+reach+" s.":"");
  var o=openStretches();txt+=" "+(o.length?o.length+" uncalibrated stretch"+(o.length>1?"es":"")+" left (STRETCH > jumps to the next).":"No uncalibrated stretches left.");
  el.textContent=txt;$("#cal-skip").disabled=!s||s.skipped;$("#cal-prev").disabled=!prevStretch(t);$("#cal-next").disabled=!nextStretch(t)}
function nextStretch(t){return openStretches().filter(function(x){return x.from_s>t+0.01})[0]}
function prevStretch(t){return openStretches().filter(function(x){return x.to_s<=t+0.01&&!(t>=x.from_s&&t<x.to_s)}).pop()}
function calOpen(t){if(!D||!API||!LM)return;vid.pause();fake=null;t=t===undefined?now():t;
  var stride=Math.max(1,Math.round(D.stride||1));C.t=t;C.frame=Math.round(t*D.fps)*stride;C.pairs=[];C.pend=null;C.H=null;C.q=null;C.hint=null;C.drag=-1;C.applying=false;
  $("#cal-title").textContent="CALIBRATE "+(D.title||run);$("#cal-msg").textContent="";$("#cal-meter").hidden=true;
  var dlg=$("#calui");if(!dlg.open)dlg.showModal();
  var w=calCv.parentElement.clientWidth||960;calCv.width=Math.round(w);calCv.height=Math.round(w*D.h/D.w);C.k=calCv.width/D.w;
  C.img=new Image();C.img.onload=calDraw;C.img.src="api/frame/"+encodeURIComponent(run)+"/"+C.frame+".jpg"; /* clean source frame, no overlay boxes */
  getJSON("api/runs/"+encodeURIComponent(run)+"/hint/"+C.frame).then(function(h){C.hint=h&&h.H_pitch2img?h:null;pitchDraw()}).catch(function(){});
  loadStatus().then(function(){stretchText()});stretchText();quality();step();calDraw();pitchDraw()}
function visibleLms(){var H=C.H||(C.hint&&C.hint.H_pitch2img);if(!H||!LM)return{};var v={};
  Object.keys(LM).forEach(function(n){var q=proj(H,LM[n][0],LM[n][1]);if(q&&q[0]>4&&q[1]>4&&q[0]<D.w-4&&q[1]<D.h-4)v[n]=q});return v}
function usedNames(){var u={};C.pairs.forEach(function(p,i){u[p.name]=i+1});return u}
function step(){var n=C.pairs.length,s;
  if(C.pend&&C.pend.lm)s="Now click the same point on the FRAME (left) for landmark "+C.pend.lm+".";
  else if(C.pend)s="Now click the matching landmark on the PITCH DIAGRAM below.";
  else if(n<4)s=(n+1)+". Click a point on the frame you can identify (line corners, penalty spot, goal-post bases). "+(4-n)+" more pair"+(n===3?"":"s")+" needed.";
  else s="Fitted with "+n+" points. Add more (8+ well spread), or DRAG a point on the frame to adjust, then APPLY.";
  $("#cal-step").textContent=s}
function calDraw(){var w=calCv.width,h=calCv.height,k=C.k;calG.clearRect(0,0,w,h);
  if(C.img&&C.img.complete&&C.img.naturalWidth)calG.drawImage(C.img,0,0,w,h);else{calG.fillStyle="#111";calG.fillRect(0,0,w,h)}
  if(C.H){drawLines(calG,C.H,k,w,h);C.pairs.forEach(function(p){var q=proj(C.H,LM[p.name][0],LM[p.name][1]);if(!q)return;calG.strokeStyle=RD;calG.lineWidth=1.5;calG.beginPath();calG.moveTo(p.x*k,p.y*k);calG.lineTo(q[0]*k,q[1]*k);calG.stroke()})}
  C.pairs.forEach(function(p,i){calG.lineWidth=2;calG.strokeStyle=i===C.drag?WH:CY;calG.beginPath();calG.arc(p.x*k,p.y*k,7,0,7);calG.stroke();
    calG.beginPath();calG.moveTo(p.x*k-11,p.y*k);calG.lineTo(p.x*k+11,p.y*k);calG.moveTo(p.x*k,p.y*k-11);calG.lineTo(p.x*k,p.y*k+11);calG.stroke();
    calG.fillStyle="#000";calG.fillRect(p.x*k+8,p.y*k-21,16+7*String(i+1).length,15);calG.fillStyle=WH;calG.font="12px monospace";calG.fillText(String(i+1),p.x*k+11,p.y*k-10)});
  if(C.pend&&!C.pend.lm){calG.strokeStyle=RD;calG.lineWidth=2.5;calG.beginPath();calG.arc(C.pend.x*k,C.pend.y*k,9,0,7);calG.stroke();calG.beginPath();calG.arc(C.pend.x*k,C.pend.y*k,2,0,7);calG.stroke()}}
function pitchDraw(){var w=pcv.width,h=pcv.height;pg.clearRect(0,0,w,h);pg.fillStyle="#000";pg.fillRect(0,0,w,h);
  pg.lineWidth=1.3;pg.strokeStyle=CY;pg.shadowColor=CY;pg.shadowBlur=reduce?0:4;pitchPolys(PL,PW).forEach(function(poly){pg.beginPath();poly.forEach(function(p,i){var q=pMap(p[0],p[1]);i?pg.lineTo(q[0],q[1]):pg.moveTo(q[0],q[1])});pg.stroke()});pg.shadowBlur=0;
  if(!LM)return;var vis=visibleLms(),used=usedNames();
  Object.keys(LM).forEach(function(n){var q=pMap(LM[n][0],LM[n][1]);
    if(vis[n]&&!used[n]){pg.strokeStyle=AM;pg.lineWidth=2;pg.beginPath();pg.arc(q[0],q[1],7,0,7);pg.stroke()}
    if(used[n]){pg.fillStyle=CY;pg.beginPath();pg.arc(q[0],q[1],5,0,7);pg.fill();pg.fillStyle=WH;pg.font="11px monospace";pg.fillText(String(used[n]),q[0]+6,q[1]-6)}
    else{pg.fillStyle="#1aa9b8";pg.beginPath();pg.arc(q[0],q[1],2.6,0,7);pg.fill()}
    if(C.pend&&C.pend.lm===n){pg.strokeStyle=RD;pg.lineWidth=2.5;pg.beginPath();pg.arc(q[0],q[1],9,0,7);pg.stroke()}})}
function quality(){var el=$("#cal-quality"),b=el.querySelector("b"),sp=el.querySelector("span"),n=C.pairs.length;el.className="calq";
  if(n<4||!C.q){b.textContent="--";sp.textContent=n<4?"Add "+(4-n)+" more point pair"+(n===3?"":"s")+" to see the fitted pitch lines.":(C.qerr||"Solving...");$("#cal-apply").disabled=true;return}
  var e=C.q.landmark_error_m,px=C.q.px_error,word,cls,extra="";
  if(n===4){word="UNCHECKED";cls="ok";extra="4 points always fit exactly, so they cannot reveal a wrong click: add more.";}
  else if(e.mean<0.5&&e.max<1.5){word="GOOD";cls="good"}else if(e.mean<1.5&&e.max<3){word="OK";cls="ok"}else{word="POOR";cls="poor";extra="A point is probably on the wrong landmark: its red line is long. Drag it or UNDO."}
  if(n>4&&n<8)extra+=(extra?" ":"")+"Only "+n+" points: 8+ well spread is more reliable on wide shots.";
  if(C.q.warnings&&C.q.warnings.length&&n>4)extra+=" "+C.q.warnings.join(" ");
  el.className="calq "+cls;b.textContent=word;sp.textContent="Fit error: mean "+e.mean.toFixed(2)+" m, worst "+e.max.toFixed(2)+" m ("+px.mean.toFixed(1)+" px) over "+n+" points. Check that the amber lines sit on the painted lines. "+extra;
  $("#cal-apply").disabled=C.applying}
function solveSoon(){clearTimeout(C.timer);C.timer=setTimeout(solveNow,120)}
function solveNow(){var n=C.pairs.length;if(n<4){C.H=null;C.q=null;quality();step();calDraw();pitchDraw();return}
  var seq=++C.seq;postJSON("api/calibration/"+encodeURIComponent(run)+"/solve",{frame:C.frame,points:C.pairs.map(function(p){return{name:p.name,image:[p.x,p.y]}})}).then(function(j){if(seq!==C.seq)return;
    if(j.error){C.H=null;C.q=null;C.qerr="Cannot fit yet: "+j.error}else{C.H=j.H_pitch2img;C.q=j;C.qerr=null}quality();step();calDraw();pitchDraw()})}
function changed(){C.H=C.pairs.length>=4?C.H:null;step();calDraw();pitchDraw();solveSoon()}
function addPair(name,x,y){C.pairs=C.pairs.filter(function(p){return p.name!==name});C.pairs.push({name:name,x:x,y:y});C.pend=null;changed()}
function calXY(ev){var r=calCv.getBoundingClientRect();return[(ev.clientX-r.left)*(calCv.width/r.width),(ev.clientY-r.top)*(calCv.height/r.height)]}
calCv.addEventListener("pointerdown",function(ev){var p=calXY(ev),k=C.k,best=-1,bd=14;C.pairs.forEach(function(q,i){var d=Math.hypot(q.x*k-p[0],q.y*k-p[1]);if(d<bd){bd=d;best=i}});
  C.down=p;C.drag=best;if(best>=0){calCv.setPointerCapture(ev.pointerId);ev.preventDefault()}});
calCv.addEventListener("pointermove",function(ev){var p=calXY(ev);showLoupe(p);if(C.drag>=0){C.pairs[C.drag].x=Math.max(0,Math.min(D.w,p[0]/C.k));C.pairs[C.drag].y=Math.max(0,Math.min(D.h,p[1]/C.k));calDraw()}});
calCv.addEventListener("pointerleave",function(){if(C.drag<0)loupe.hidden=true});
calCv.addEventListener("pointerup",function(ev){var p=calXY(ev);if(C.drag>=0){C.drag=-1;changed();return}
  if(C.down&&Math.hypot(p[0]-C.down[0],p[1]-C.down[1])>6)return;var x=p[0]/C.k,y=p[1]/C.k;
  if(C.pend&&C.pend.lm)addPair(C.pend.lm,x,y);else{C.pend={x:x,y:y};step();calDraw();pitchDraw()}});
pcv.addEventListener("click",function(ev){if(!LM)return;var r=pcv.getBoundingClientRect(),xy=pUnmap((ev.clientX-r.left)*(pcv.width/r.width),(ev.clientY-r.top)*(pcv.height/r.height)),best=null,bd=5;
  Object.keys(LM).forEach(function(n){var d=Math.hypot(LM[n][0]-xy[0],LM[n][1]-xy[1]);if(d<bd){bd=d;best=n}});
  if(!best){$("#cal-step").textContent="Click closer to a landmark dot (line corners, spots, post bases, centre-circle points).";return}
  if(C.pend&&!C.pend.lm)addPair(best,C.pend.x,C.pend.y);else{C.pend={lm:best};step();pitchDraw();calDraw()}});
function showLoupe(p){if(!C.img||!C.img.naturalWidth){loupe.hidden=true;return}loupe.hidden=false;loupe.classList.toggle("left",p[0]>calCv.width*0.6&&p[1]<200);
  var Z=4,S=loupe.width,sx=p[0]/C.k*(C.img.naturalWidth/D.w),sy=p[1]/C.k*(C.img.naturalHeight/D.h),half=S/(2*Z);
  lg.imageSmoothingEnabled=false;lg.fillStyle="#000";lg.fillRect(0,0,S,S);lg.drawImage(C.img,sx-half,sy-half,2*half,2*half,0,0,S,S);
  var k=Z*C.img.naturalWidth/D.w;C.pairs.forEach(function(q,i){var dx=(q.x-sx*D.w/C.img.naturalWidth)*k+S/2,dy=(q.y-sy*D.h/C.img.naturalHeight)*k+S/2;lg.strokeStyle=CY;lg.lineWidth=2;lg.beginPath();lg.arc(dx,dy,6,0,7);lg.stroke()});
  lg.strokeStyle=AM;lg.lineWidth=1;lg.beginPath();lg.moveTo(S/2,0);lg.lineTo(S/2,S/2-6);lg.moveTo(S/2,S/2+6);lg.lineTo(S/2,S);lg.moveTo(0,S/2);lg.lineTo(S/2-6,S/2);lg.moveTo(S/2+6,S/2);lg.lineTo(S,S/2);lg.stroke()}
$("#cal-undo").addEventListener("click",function(){if(C.pend)C.pend=null;else C.pairs.pop();changed()});
$("#cal-clear").addEventListener("click",function(){C.pend=null;C.pairs=[];C.H=null;C.q=null;changed()});
$("#calui").addEventListener("keydown",function(e){if((e.ctrlKey||e.metaKey)&&e.key==="z"){e.preventDefault();$("#cal-undo").click()}});
$("#cal-close").addEventListener("click",function(){$("#calui").close()});
function jumpStretch(dir){var s=dir>0?nextStretch(C.t):prevStretch(C.t);
  if(!s)return;var had=C.pairs.length;vid.currentTime=s.t;calOpen(s.t);if(had)$("#cal-msg").textContent="Moved to "+s.from_s.toFixed(1)+"-"+s.to_s.toFixed(1)+" s; the "+had+" unapplied point(s) of the previous frame were discarded."}
$("#cal-next").addEventListener("click",function(){jumpStretch(1)});$("#cal-prev").addEventListener("click",function(){jumpStretch(-1)});
$("#cal-skip").addEventListener("click",function(){var s=stretchAt(C.t);if(!s)return;postJSON("api/runs/"+encodeURIComponent(run)+"/skip-stretch",{from_s:s.from_s,to_s:s.to_s,skip:true}).then(function(j){
  if(j.error){$("#cal-msg").textContent="Could not mark: "+j.error;return}$("#cal-msg").textContent="Marked "+s.from_s.toFixed(1)+"-"+s.to_s.toFixed(1)+" s as not calibratable; it is no longer offered.";loadStatus().then(stretchText)})});
$("#cal-apply").addEventListener("click",function(){if(!C.H||C.applying)return;C.applying=true;$("#cal-apply").disabled=true;
  var s=stretchAt(C.t)||{from_s:Math.max(0,C.t-((ST&&ST.manual_reach_s)||2.3)),to_s:C.t+((ST&&ST.manual_reach_s)||2.3)},before={clip:ST?ST.calibrated_fraction:0,str:confRange(s.from_s,s.to_s)},m=$("#cal-meter");
  meter(m,0,"SAVING");postJSON("api/calibration/"+encodeURIComponent(run),{frame:C.frame,points:C.pairs.map(function(p){return{name:p.name,image:[p.x,p.y]}})}).then(function(j){
    if(j.error)throw new Error(j.error);return postJSON("api/runs/"+encodeURIComponent(run)+"/apply-calibration",{})}).then(function(job){if(job.error)throw new Error(job.error);
    return new Promise(function(res,rej){(function poll(){getJSON("api/jobs/"+job.id).then(function(st){
      if(st.status==="done")return res(st);if(st.status==="failed"||st.status==="cancelled")return rej(new Error(st.error||st.status));
      meter(m,st.percent||0,(st.stage_label||"queued").toUpperCase()+" "+Math.round(st.percent||0)+" %");setTimeout(poll,1000)}).catch(rej)})()})}).then(function(){
    var r=run;return loadRun(r).then(function(){return loadStatus()}).then(function(){meter(m,100,"APPLIED","done");C.applying=false;
      var after={clip:ST?ST.calibrated_fraction:0,str:confRange(s.from_s,s.to_s)},o=openStretches();
      $("#cal-msg").textContent="APPLIED. Clip calibrated: "+pct(before.clip)+" -> "+pct(after.clip)+". Stretch "+s.from_s.toFixed(1)+"-"+s.to_s.toFixed(1)+" s: "+pct(before.str)+" -> "+pct(after.str)+". "+
        (o.length?o.length+" uncalibrated stretch"+(o.length>1?"es":"")+" left: STRETCH > to continue.":"No uncalibrated stretches left.");stretchText();quality()})}).catch(function(e){C.applying=false;meter(m,100,"FAILED","bad");$("#cal-msg").textContent="Apply failed: "+e.message;quality()})});
$("#k-cal").addEventListener("click",function(){calOpen()});
/* ============ uploads + jobs (local viewer only) ============ */
var jobState={},pollT=null,upLen=null,uploading=false;
function jobHtml(j){var st=j.status,act=st==="queued"||st==="running",p=st==="done"?100:(j.percent||0),r=j.result,e=j.estimate;
  var name=j.kind==="process"?(j.upload&&j.upload.display_name)+" -> "+j.run:"RE-PROJECT "+j.run;
  var h='<div class="job" data-job="'+esc(j.id)+'"><div class="jh"><span class="jt">'+esc(name)+'</span><span class="lamp '+(st==="done"?"ok":act?"warn":"bad")+(st==="running"&&!reduce?" blink":"")+'"><i></i><b>'+esc(st.toUpperCase())+"</b></span></div>";
  h+='<div class="note">'+esc(j.stage_label||"")+(st==="running"?" &middot; "+p.toFixed(0)+" % &middot; ETA "+dur(j.eta_s)+" (rough)":"")+(e&&e.total_s?" &middot; estimated "+dur(e.total_s)+" for "+e.processed_frames+" processed frames":"")+"</div>";
  h+='<div class="meter'+(st==="done"?" done":act?"":" bad")+'" role="progressbar" aria-label="Job progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+Math.round(p)+'"><i style="--p:'+p+'%"></i><span>'+p.toFixed(0)+" %</span></div>";
  if(j.error)h+='<div class="note err">ERROR: '+esc(j.error)+"</div>";
  if(st==="done"&&r)h+='<div class="note">'+(j.kind==="process"?("Auto-calibration: "+(r.calibration?pct(r.calibration.calibrated_fraction)+" of frames passed the gate":"unavailable")+(r.shots_needing_calibration?" &middot; open it and press CALIBRATE to fix the rest":"")+" &middot; took "+dur(r.wall_s)):("Now calibrated: "+pct((r.calibration||{}).calibrated_fraction)+" of frames"))+"</div>";
  h+='<div class="keys">'+(act?'<button type="button" data-cancel="'+esc(j.id)+'">CANCEL</button>':"")+(st==="done"?'<button type="button" data-open="'+esc(j.run)+'">OPEN CLIP</button>':"")+"</div>";
  if(j.log_tail&&j.log_tail.length)h+="<details><summary>LOG</summary><pre>"+esc(j.log_tail.join("\n"))+"</pre></details>";
  return h+"</div>"}
function pollJobs(){clearTimeout(pollT);getJSON("api/jobs").then(function(d){var open={},n=0,L=$("#joblist");
  if($("#upui").open){L.querySelectorAll("details[open]").forEach(function(x){open[x.parentNode.getAttribute("data-job")]=1});
    L.innerHTML=d.jobs.length?d.jobs.map(jobHtml).join(""):"<p class=note>No jobs yet.</p>";
    L.querySelectorAll(".job").forEach(function(x){var dd=x.querySelector("details");if(dd&&open[x.getAttribute("data-job")])dd.open=true})}
  d.jobs.forEach(function(j){var act=j.status==="queued"||j.status==="running";if(act)n++;if(jobState[j.id]&&jobState[j.id]!=="done"&&j.status==="done"&&j.kind==="process")jobDone(j);jobState[j.id]=j.status});
  badge($("#up-badge"),n);pollT=setTimeout(pollJobs,n||$("#upui").open?2000:15000)}).catch(function(){pollT=setTimeout(pollJobs,5000)})}
function refreshRuns(){return getJSON("runs.json").then(function(runs){var s=$("#clip"),keep=s.value;s.innerHTML="";
  runs.forEach(function(r){var e=document.createElement("option");e.value=r.name;e.textContent=r.title;s.appendChild(e)});if(keep)s.value=keep;
  $("#mode").textContent=runs.length+" clip"+(runs.length===1?"":"s")+" on this server";return runs})}
function openRun(name){$("#upui").close();return refreshRuns().then(function(){$("#clip").value=name;return loadRun(name)}).then(function(){setHash()})}
function jobDone(j){refreshRuns().then(function(){$("#up-msg").textContent="NEW CLIP READY: "+j.run+" (now in CLIP SELECT)."})}
function showEst(){var f=$("#up-file").files[0];if(!f)return;var secs=+$("#up-secs").value||0,stride=$("#up-stride").value;
  if(!upLen){$("#up-est").textContent=mb(f.size)+" MB. This browser cannot read the clip length, so there is no estimate yet: the server measures it right after the upload.";return}
  getJSON("api/estimate?duration="+upLen+"&fps=25&stride="+stride+(secs?"&max_seconds="+secs:"")).then(function(e){if(e.error)return;
    $("#up-est").textContent=mb(f.size)+" MB, clip "+dur(upLen)+(secs&&secs<upLen?", processing only the first "+dur(secs):"")+": about "+e.processed_frames+" processed frames (25 fps assumed until the server reads the real rate). ESTIMATED TIME ON THIS CPU: "+dur(e.total_s)+" (tracking "+dur(e.stages_s.tracking)+", calibration "+dur(e.stages_s.calibration)+")."+(e.total_s>900?" Consider FIRST N SECONDS to try a short piece first.":"")})}
function upPick(){var f=$("#up-file").files[0],go=$("#up-go");upLen=null;go.disabled=true;$("#up-est").textContent="";if(!f)return;
  var ext=(f.name.match(/\.[^.]+$/)||[""])[0].toLowerCase();
  if(API.exts.indexOf(ext)<0){$("#up-est").textContent="NOT ACCEPTED: only "+API.exts.join(" ")+" files.";return}
  if(f.size>API.max_bytes){$("#up-est").textContent="TOO LARGE: "+mb(f.size)+" MB, the limit is "+mb(API.max_bytes)+" MB.";return}
  go.disabled=false;var v=document.createElement("video"),u=URL.createObjectURL(f);v.preload="metadata";v.muted=true;
  v.onloadedmetadata=function(){upLen=isFinite(v.duration)?v.duration:null;URL.revokeObjectURL(u);showEst()};v.onerror=function(){URL.revokeObjectURL(u);showEst()};v.src=u;showEst()}
function upSend(){var f=$("#up-file").files[0];if(!f)return;var secs=+$("#up-secs").value||0,x=new XMLHttpRequest(),go=$("#up-go"),m=$("#up-xfer");
  x.open("POST","api/upload?filename="+encodeURIComponent(f.name)+"&stride="+$("#up-stride").value+"&profile="+$("#up-profile").value+(secs?"&max_seconds="+secs:""));
  x.setRequestHeader("Content-Type",/^video\//.test(f.type)?f.type:"application/octet-stream");
  x.upload.onprogress=function(e){if(e.lengthComputable)meter(m,e.loaded/e.total*100,"UPLOAD "+mb(e.loaded)+" / "+mb(e.total)+" MB")};
  x.onload=function(){uploading=false;var j;try{j=JSON.parse(x.responseText)}catch(e){j={error:"HTTP "+x.status}}
    if(x.status===202){meter(m,100,"UPLOADED","done");$("#up-msg").textContent="UPLOADED. Job "+j.id+" queued; it becomes clip "+j.run+". You can close this; jobs keep running.";$("#up-file").value="";upLen=null;$("#up-est").textContent="";pollJobs()}
    else{meter(m,100,"REJECTED","bad");$("#up-msg").textContent="REJECTED ("+x.status+"): "+(j.error||"");go.disabled=false}};
  x.onerror=function(){uploading=false;meter(m,100,"FAILED","bad");$("#up-msg").textContent="UPLOAD FAILED (connection closed; too large or server stopped?)";go.disabled=false};
  uploading=true;go.disabled=true;$("#up-msg").textContent="";meter(m,0,"UPLOAD 0 %");x.send(f)}
function initLocal(){$("#k-upload").hidden=false;$("#up-limit").textContent=mb(API.max_bytes)+" MB";$("#up-rate").textContent=(API.cost.track_per_frame+API.cost.cal_per_frame).toFixed(2);$("#up-key").textContent=Math.round(API.cost.cal_per_key);
  $("#k-upload").addEventListener("click",function(){$("#upui").showModal();pollJobs()});
  $("#up-close").addEventListener("click",function(){$("#upui").close()});
  $("#up-file").addEventListener("change",upPick);$("#up-secs").addEventListener("input",showEst);$("#up-stride").addEventListener("change",showEst);$("#up-go").addEventListener("click",upSend);
  $("#joblist").addEventListener("click",function(e){var b=e.target.closest("button");if(!b)return;
    if(b.hasAttribute("data-cancel")){b.disabled=true;postJSON("api/jobs/"+b.getAttribute("data-cancel")+"/cancel",{}).then(pollJobs)}
    if(b.hasAttribute("data-open"))openRun(b.getAttribute("data-open"))});
  addEventListener("beforeunload",function(e){if(uploading){e.preventDefault();e.returnValue=""}});
  pollJobs();if(run)loadStatus().then(showCalKey)}
function showCalKey(){$("#k-cal").hidden=!(API&&LM&&D&&ST&&ST.has_video!==false)}
getJSON("mode.json").then(function(m){if(!m.calibration_editing||!m.uploads||!m.upload)return; /* public viewer: nothing of this exists */
  API=m.upload;return getJSON("landmarks.json").then(function(l){LM=l;initLocal()})}).catch(function(){});
/* ---------- run loading ---------- */
function loadRun(name){if(name!==run&&$("#calui").open)$("#calui").close();run=name;trailCache={};sel=null;ST=null;$("#k-cal").hidden=true;
  return getJSON(name+"/wall.json").then(function(d){
    D=d;document.title=d.title+" | FootballVision";$("#title").textContent=d.title;$("#notes").textContent=d.notes||"";
    var cs=d.cal&&d.cal.summary;lamp($("#lamp-cal"),d.calibrated?(cs&&cs.calibrated_fraction<0.7?"warn":"ok"):"bad",d.calibrated?(cs?"CALIBRATED "+Math.round(cs.calibrated_fraction*100)+"% OF FRAMES":"CALIBRATED"):"NO CALIBRATION");var kl=$("#k-lines");kl.hidden=!d.cal;linesOn=false;kl.setAttribute("aria-pressed","false");lamp($("#lamp-src"),d.synthetic?"warn":"ok",d.synthetic?"SYNTHETIC DATA":"REAL FOOTAGE");
    $("#foot").innerHTML=(d.attribution||"")+' &middot; <a href="'+name+'/tracks.csv">tracks.csv</a>';
    vid.innerHTML='<source src="'+name+'/overlay.mp4" type="video/mp4"><source src="'+name+'/overlay.webm" type="video/webm">';vid.load();
    var gb=$("#k-gt");gb.hidden=!d.gt;gtOn=false;gb.setAttribute("aria-pressed","false");
    fit();cur=-1;draw(true);renderInfo();selListeners.forEach(function(f){f(null)});if(mod3)mod3.then(function(m){m&&m.reset&&m.reset(WALL)});
    if(API)loadStatus().then(showCalKey)})}
function init(){var o=hp();fake=o.ft!==undefined?parseFloat(o.ft):null;
  refreshRuns().then(function(runs){var s=$("#clip");
    var pick=runs.some(function(r){return r.name===o.run})?o.run:(runs[0]&&runs[0].name);if(!pick)return;s.value=pick;
    s.addEventListener("change",function(){loadRun(s.value).then(function(){setHash()})});
    loadRun(pick).then(function(){
      if(o.t!==undefined)vid.addEventListener("loadedmetadata",function(){vid.currentTime=parseFloat(o.t)},{once:true});
      if(o.view==="3d")setView("3d",true);
      if(o.sel!==undefined&&D.players[o.sel])select({id:+o.sel})})}).catch(function(e){$("#notes").textContent="Could not load clip list: "+e.message})}
fit();init();
})();
