"""Render verified Arena replays into an MP4, thumbnail and YouTube metadata.

Uses the actual UO web renderer in an isolated headless browser. No game login,
no screen scraping of a user's desktop, no invented combat or speech.
"""
from __future__ import annotations
import argparse
import contextlib
import hashlib
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import subprocess
import threading
import urllib.parse
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from . import replay

ID = re.compile(r'^[0-9a-f]{32}$')
INTRO = 2
OUTRO = 4


def atomic(path, value, private=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600 if private else 0o644)
    with os.fdopen(fd,'w') as out:
        json.dump(value,out,ensure_ascii=False,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())
    os.replace(tmp,path)
    if private:os.chmod(path,0o600)


def eligible(meta, training=True):
    return (ID.fullmatch(str(meta.get('id',''))) is not None and meta.get('complete') is True
            and meta.get('visualVersion')==1 and not meta.get('aborted') and not meta.get('dropped')
            and (training or not meta.get('training')) and 20000<=meta.get('durationMs',0)<=900000)


def text(value, limit):
    return re.sub(r'[<>\x00-\x1f]', '', str(value))[:limit]


def metadata(meta, rows, base):
    h,end=rows[0],rows[-1];players=h['players'];rules='5x Mage' if h['rules'].startswith('5x') else '7x + Explosion Potions'
    kind='Training sparring' if h.get('training') else 'Ranked duel' if h.get('ranked') else 'Friendly duel'
    title=text(f"Ultima Online PvP | {players[0]['name']} vs {players[1]['name']} | {rules}",100)
    winner=next((p['name'] for p in players if p['serial']==end.get('winner')),'Draw')
    descriptions=[f'{kind} at UO Tavern Arena.',f"Result: {winner} | Score: {' - '.join(map(str,end.get('score',[])))}",f'Rules: {rules}',
       '', 'Watch the interactive replay:',f"{base}/replay/?replay={meta['id']}",'',
       'Join the arena with ClassicUO or Anima: arena.uotavern.com, port 2593.',
       'Run your own agent: https://arena.uotavern.com/#run','',
       'This video reconstructs a server-recorded match using the UO game renderer and recorded game sounds. Outcomes are decided by the server.']
    for p in players:
        profile=p.get('profile') or {}
        if profile.get('kind')=='bot':descriptions.append(text(f"{p['name']}: bot label {profile.get('model','')} / {profile.get('version','')} / {profile.get('policy','')} (self-reported).",220))
    descriptions+=['','Timeline','0:00 UO Tavern Arena']
    seen=set()
    for row in rows:
        if row.get('type')=='frame' and row.get('phase')=='Fighting' and row.get('round') not in seen:
            seen.add(row.get('round'));seconds=int(row['t']/1000)+INTRO
            descriptions.append(f'{seconds//60}:{seconds%60:02} Round {row["round"]}')
    descriptions+=['','Independent fan project. Ultima Online belongs to its respective owners.','#UltimaOnline #PvP #UOTavern']
    return {'snippet':{'title':title,'description':re.sub(r'[<>\x00-\x09\x0b-\x1f]', '', '\n'.join(descriptions))[:4900],
            'tags':['Ultima Online','UO Tavern','PvP','duel','game AI'],'categoryId':'20','defaultLanguage':'en'},
            'status':{'privacyStatus':'public','selfDeclaredMadeForKids':False},'replayId':meta['id']}


@contextlib.contextmanager
def viewer_server(client_web, base, replay_id, raw, cache):
    web=Path(client_web).resolve();cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    if not (web/'js/15-replay.js').is_file():raise ValueError('Point --client-web at the replay-enabled anima-client web directory')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self):
            parsed=urllib.parse.urlsplit(self.path);path=urllib.parse.unquote(parsed.path)
            try:
                if path==f'/duel/replays/{replay_id}.jsonl':body=raw;mime='application/x-ndjson'
                elif path=='/replay/video-export.js':body=(Path(__file__).parent/'media/video-export.js').read_bytes();mime='text/javascript'
                elif path.startswith('/replay/'):
                    rel=path[len('/replay/'):] or 'index.html';file=(web/rel).resolve()
                    if not file.is_relative_to(web):raise ValueError('Invalid path')
                    if file.is_file():
                        body=file.read_bytes();mime=mimetypes.guess_type(file)[0] or 'application/octet-stream'
                        if rel=='index.html':body=body.replace(b'</body>',b'<script src="video-export.js"></script></body>')
                    else:
                        # Assets only, from the configured Arena origin; no arbitrary proxy URL.
                        if not re.fullmatch(r'(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+',rel):raise ValueError('Invalid asset')
                        url=base+self.path;key=hashlib.sha256(url.encode()).hexdigest();dest=cache/key
                        if dest.exists():body=dest.read_bytes()
                        else:
                            body=replay.fetch(url);tmp=dest.with_suffix('.tmp');tmp.write_bytes(body);tmp.replace(dest)
                        mime=mimetypes.guess_type(rel)[0] or 'application/octet-stream'
                else:self.send_error(404);return
                self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except Exception:self.send_error(502,'Replay asset unavailable')
    server=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{server.server_port}/replay/?replay={replay_id}&thumbnail=1'
    finally:server.shutdown();server.server_close();thread.join()


def soundtrack(info,base,directory,duration):
    import numpy as np
    rate=48000;mix=np.zeros((math.ceil(duration*rate),2),dtype=np.float32);cache={};audible=0
    for event in info['sounds']:
        sid=event['sound']
        if sid not in cache:
            raw=replay.fetch(f'{base}/replay/sound/{sid}.wav')
            with wave.open(io.BytesIO(raw),'rb') as w:
                if w.getsampwidth()!=2 or w.getnchannels() not in (1,2):raise ValueError('Unsupported UO sound format')
                source=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32).reshape(-1,w.getnchannels()).mean(axis=1)/32768
                n=round(len(source)*rate/w.getframerate());sample=np.interp(np.arange(n)*w.getframerate()/rate,np.arange(len(source)),source).astype(np.float32)
                cache[sid]=sample
        sample=cache[sid];dx=event['x']-info['center']['x'];dy=event['y']-info['center']['y']
        positional=bool(event['x'] or event['y']);volume=max(0,1-max(abs(dx),abs(dy))/22)**2 if positional else 1
        pan=max(-1,min(1,(dx-dy)/16)) if positional else 0
        start=round((INTRO+event['t']/1000)*rate);n=min(len(sample),len(mix)-start)
        if n>0 and volume:
            gains=np.array([math.cos((pan+1)*math.pi/4),math.sin((pan+1)*math.pi/4)])*.7*volume
            mix[start:start+n]+=sample[:n,None]*gains;audible+=1
    peak=float(np.max(np.abs(mix))) if mix.size else 0
    if peak>.95:mix*=.95/peak
    path=directory/'soundtrack.wav'
    with wave.open(str(path),'wb') as w:w.setnchannels(2);w.setsampwidth(2);w.setframerate(rate);w.writeframes((mix*32767).astype('<i2').tobytes())
    return path,{'events':len(info['sounds']),'audibleEvents':audible,'peak':peak}


def render(replay_id, output, client_web, base='https://arena.uotavern.com', fps=30, width=1920, height=1080):
    from playwright.sync_api import sync_playwright
    import imageio_ffmpeg
    if not ID.fullmatch(replay_id):raise ValueError('Invalid replay ID')
    if fps not in (15,30) or width%2 or height%2 or not 640<=width<=1920 or not 360<=height<=1080:raise ValueError('Invalid video format')
    base=base.rstrip('/');parsed=urllib.parse.urlsplit(base)
    if parsed.scheme!='https' or parsed.path or parsed.username or parsed.query:raise ValueError('Use an HTTPS Arena origin')
    directory=Path(output)/replay_id;directory.mkdir(parents=True,exist_ok=True)
    meta=next((r for r in replay.index(base) if r['id']==replay_id),None)
    if not meta or not eligible(meta):raise ValueError('Choose a complete, non-aborted visual replay, 20 seconds to 15 minutes')
    raw=replay.fetch(f'{base}/duel/replays/{replay_id}.jsonl');rows=replay.validate(raw,meta)
    # validate returns the parsed rows in the established replay contract.
    if not isinstance(rows,list):rows=[json.loads(line) for line in raw.splitlines()]
    (directory/'replay.jsonl').write_bytes(raw);atomic(directory/'source.json',meta)
    yt=metadata(meta,rows,base);atomic(directory/'youtube.json',yt)
    (directory/'description.txt').write_text(yt['snippet']['description']+'\n')
    total=INTRO+rows[-1]['t']/1000+OUTRO;frame_count=math.ceil(total*fps)
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe();temp=directory/'video.partial.mp4';final=directory/'video.mp4'
    with viewer_server(client_web,base,replay_id,raw,Path(output)/'asset-cache') as url, sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--use-angle=swiftshader','--enable-webgl','--enable-unsafe-swiftshader'])
        try:
            page=browser.new_page(viewport={'width':width,'height':height},device_scale_factor=1)
            page.goto(url,wait_until='domcontentloaded',timeout=60000)
            page.wait_for_function("document.body.dataset.replayReady==='true' || document.querySelector('#replay-error')?.textContent",timeout=180000)
            error=page.locator('#replay-error').inner_text()
            if error:raise RuntimeError(error)
            info=page.evaluate('ArenaVideo.init()')
            # Cancel thumbnail-only styling; retain the actual game stats and result.
            page.add_style_tag(content='#replay-stats{display:flex!important}#replay-result:not([hidden]){display:block!important}')
            sound,audio=soundtrack(info,base,directory,total)
            with (directory/'encoder.log').open('wb') as log:
                proc=subprocess.Popen([ffmpeg,'-y','-loglevel','warning','-f','image2pipe','-vcodec','mjpeg','-framerate',str(fps),'-i','pipe:0','-i',str(sound),'-map','0:v:0','-map','1:a:0','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-movflags','+faststart','-t',str(total),str(temp)],stdin=subprocess.PIPE,stderr=log)
                try:
                    for n in range(frame_count):
                        t=max(0,min(info['end']['t'],(n/fps-INTRO)*1000));state=page.evaluate('(t)=>ArenaVideo.frame(t)',t)
                        proc.stdin.write(page.screenshot(type='jpeg',quality=92))
                        if n% (fps*5)==0:print(json.dumps({'event':'render','replay':replay_id,'seconds':round(n/fps,1),'total':round(total,1)}),flush=True)
                    proc.stdin.close()
                    if proc.wait(timeout=120)!=0:raise RuntimeError('Video encoder failed; inspect encoder.log')
                except BaseException:
                    proc.kill();proc.wait();raise
            sample=next((x['t']+180 for x in info['visuals'] if x.get('kind')==1),info['end']['t']*.4)
            page.evaluate('(t)=>ArenaVideo.frame(t)',min(sample,info['end']['t']*.85))
            page.screenshot(path=str(directory/'thumbnail.jpg'),type='jpeg',quality=92)
        finally:browser.close()
    # Decode the complete finished artifact before making it eligible for upload.
    subprocess.run([ffmpeg,'-v','error','-i',str(temp),'-f','null','-'],check=True,capture_output=True)
    temp.replace(final)
    manifest={'schema':1,'replayId':replay_id,'sourceSha256':meta['sha256'],'videoSha256':hashlib.sha256(final.read_bytes()).hexdigest(),'duration':total,'fps':fps,'width':width,'height':height,'frames':frame_count,'audio':audio,'renderComplete':True}
    atomic(directory/'manifest.json',manifest);print(json.dumps({'event':'render_complete','directory':str(directory),'audio':audio}),flush=True)
    return directory


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--replay',required=True);p.add_argument('--output',type=Path,default=Path('.logs/youtube'));p.add_argument('--client-web',type=Path,required=True);p.add_argument('--base',default='https://arena.uotavern.com');p.add_argument('--fps',type=int,default=30);p.add_argument('--width',type=int,default=1920);p.add_argument('--height',type=int,default=1080);a=p.parse_args()
    render(a.replay,a.output,a.client_web,a.base,a.fps,a.width,a.height)
if __name__=='__main__':main()
