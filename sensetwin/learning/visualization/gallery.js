const trials=[...document.querySelectorAll('figure[data-outcome]')];
const search=document.querySelector('[data-search]');
let filter='all';
function applyFilter(){
 let shown=0;
 for(const trial of trials){
  trial.hidden=(filter!=='all'&&trial.dataset.outcome!==filter)||!trial.dataset.seed.includes(search.value.trim());
  if(trial.hidden)trial.querySelectorAll('video').forEach(v=>v.pause());else shown++;
 }
 document.querySelector('[data-empty]').hidden=shown>0;
 for(const section of document.querySelectorAll('section'))section.hidden=![...section.querySelectorAll('figure')].some(f=>!f.hidden);
}
search.addEventListener('input',applyFilter);
document.querySelectorAll('[data-filter]').forEach(button=>button.addEventListener('click',()=>{
 filter=button.dataset.filter;
 document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
 applyFilter();
}));
for(const trial of trials){
 const videos=[...trial.querySelectorAll('video')], master=videos[0];
 const play=trial.querySelector('[data-play]'),seek=trial.querySelector('[data-seek]'),clock=trial.querySelector('output');
 trial.querySelectorAll('[data-expand]').forEach(button=>button.addEventListener('click',()=>{
  button.parentElement.querySelector('video').requestFullscreen().catch(()=>{clock.textContent='请使用视频下载链接打开大图';});
 }));
 const fps=Number(trial.dataset.fps)||30;
 const duration=()=>Number.isFinite(master.duration)?master.duration:0;
 const move=t=>{for(const v of videos)if(v.readyState>=1)v.currentTime=Math.max(0,Math.min(t,Number.isFinite(v.duration)?v.duration:t));};
 const pause=()=>{videos.forEach(v=>v.pause());play.textContent='同步播放';};
 const update=()=>{seek.max=duration();seek.value=master.currentTime;clock.textContent=master.currentTime.toFixed(2)+' / '+duration().toFixed(2)+' s';};
 play.addEventListener('click',async()=>{
  if(!master.paused){pause();return;}
  trials.filter(t=>t!==trial).forEach(t=>t.querySelectorAll('video').forEach(v=>v.pause()));
  if(master.ended)move(0);
  try{await Promise.all(videos.map(v=>v!==master&&master.currentTime>=v.duration?Promise.resolve():v.play()));play.textContent='暂停';}
  catch{pause();clock.textContent='播放受阻，请重试';}
 });
 trial.querySelector('[data-step]').addEventListener('click',()=>{pause();move(master.currentTime+1/fps);update();});
 trial.querySelector('[data-start]').addEventListener('click',()=>{pause();move(0);update();});
 trial.querySelector('[data-end]').addEventListener('click',()=>{pause();move(Math.max(0,duration()-1/fps));update();});
 seek.addEventListener('input',()=>{move(Number(seek.value));update();});
 trial.querySelector('[data-rate]').addEventListener('change',e=>videos.forEach(v=>v.playbackRate=Number(e.target.value)));
 master.addEventListener('loadedmetadata',update);master.addEventListener('timeupdate',()=>{
  update();
  if(!master.paused)for(const v of videos.slice(1)){
   if(v.readyState>=2&&Math.abs(v.currentTime-master.currentTime)>0.10)v.currentTime=Math.min(master.currentTime,v.duration);
   if(v.paused&&master.currentTime<v.duration)v.play().catch(pause);
  }
 });
 master.addEventListener('ended',pause);
 master.addEventListener('pause',()=>{if(master.paused)pause();});
 master.addEventListener('play',()=>{videos.slice(1).forEach(v=>{v.currentTime=Math.min(master.currentTime,v.duration);if(master.currentTime<v.duration)v.play().catch(pause);else v.pause();});play.textContent='暂停';});
 master.addEventListener('seeking',()=>{for(const v of videos.slice(1))if(v.readyState>=1&&Math.abs(v.currentTime-master.currentTime)>1/fps)v.currentTime=master.currentTime;});
 for(const v of videos)v.addEventListener('error',()=>{pause();clock.textContent='视频未能加载';});
 update();
}
