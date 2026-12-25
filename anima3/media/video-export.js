// Loaded only by the local video worker, after the pinned replay viewer scripts.
// The shard's timestamps drive every exported frame; browser wall time does not.
window.ArenaVideo = {
  async init() {
    if (!replayData || !app) throw Error('Replay is not ready');
    replayPlaying=false; audioMuted=true; replayRate=1;
    const css=document.createElement('style');
    css.textContent='#replay-controls{display:none!important}#replay-stats{top:24px;left:24px;right:24px;font:20px system-ui}.replay-fighter{width:310px;padding:14px}.replay-resource{height:26px}.resource-text{line-height:26px}#replay-result button,#replay-result a{display:none!important}#replay-result{font-size:24px;width:600px}#arena-video-brand,#arena-video-footer{display:block!important;position:fixed;left:50%;transform:translateX(-50%);z-index:1900;background:#111923ed;color:#f2d399;border:1px solid #ad8c51;border-radius:8px;text-align:center;font:22px system-ui;padding:12px 25px;pointer-events:none}#arena-video-brand{top:24px}#arena-video-footer{bottom:24px;min-width:600px}';
    document.head.appendChild(css);
    for(const id of ['arena-video-brand','arena-video-footer']){const e=document.createElement('div');e.id=id;document.body.appendChild(e);}
    document.getElementById('arena-video-brand').textContent='UO TAVERN ARENA · arena.uotavern.com';
    replaySeek(0);
    await this.frame(0);
    return {header:replayData.header,end:replayData.end,center:replayData.center,sounds:replayData.visuals.filter(e=>e.sound!==undefined),visuals:replayData.visuals.filter(e=>e.g || e.kind===1).map(e=>({t:e.t,kind:e.kind}))};
  },
  async frame(ms) {
    if(!Number.isFinite(ms) || ms<0 || ms>replayData.end.t) throw Error('Invalid frame time');
    if(ms<replayTime)replaySeek(ms);
    replayTime=ms; replayPlaying=false; replayLastSyncWall=-Infinity;
    // Retry drawing until assets requested by this exact pose are decoded.
    const deadline=performance.now()+20000;
    for(let pass=0;pass<8;pass++){
      replayDraw();
      while(loading.size || texQueue.size){
        if(performance.now()>deadline)throw Error('Texture decode timeout');
        pumpTextures();await new Promise(r=>setTimeout(r,10));
      }
      await new Promise(requestAnimationFrame);
      if(pass>0 && !loading.size && !texQueue.size)break;
    }
    replayDraw();
    const state=replayAt(replayData.frames,ms);
    const kind=replayData.header.training?'Training sparring':replayData.header.ranked?'Ranked duel':'Friendly duel';
    const rules=replayData.header.rules.startsWith('5x')?'5x Mage':'7x + Explosion Potions';
    document.getElementById('arena-video-footer').textContent=kind+' · '+rules+' · '+(state?.phase || 'Preparing')+' · '+(state?.score || [0,0]).join(' — ')+(state?.showdown?' · SHOWDOWN':'');
    return {time:ms,textureFailures:texFailures.size};
  }
};
