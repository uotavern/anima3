"""One bounded pass of Arena's video queue; suitable for launchd/systemd timers."""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
from . import replay
from .video import render,eligible,atomic
from .youtube import upload,job_lock


def run(config):
    output=Path(config['output']).expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
    with job_lock(output):
        enabled=config.get('uploadEnabled') is True
        if enabled and (not config.get('channelId') or not Path(config['token']).expanduser().is_file()):
            raise ValueError('Configure the intended channel and authorize before enabling uploads')
        maximum=config.get('maxUploadsPerDay',1)
        if type(maximum) is not int or not 1<=maximum<=5:raise ValueError('Daily limit must be 1–5')
        today=dt.datetime.now(dt.timezone.utc).date().isoformat()
        states=[json.loads(p.read_text()) for p in output.glob('*/youtube-upload.json')]
        sent=sum(s.get('uploadedUtc','').startswith(today) for s in states)
        base=config.get('base','https://arena.uotavern.com')
        entries=[m for m in replay.index(base) if eligible(m,config.get('includeTraining',True)) and m.get('started','')>=config['sinceUtc']]
        entries.sort(key=lambda m:m.get('started',''))
        for meta in entries:
            folder=output/meta['id'];state=folder/'youtube-upload.json'
            if state.exists() and json.loads(state.read_text()).get('videoId'):
                # Recheck processing/privacy until public, never reinsert a finished upload.
                s=json.loads(state.read_text())
                if enabled and not s.get('publicVerified'):
                    receipt=upload(folder,Path(config['token']).expanduser(),config['channelId'],config.get('privacy','public'))
                    return {'event':'verified','replay':meta['id'],'publicVerified':receipt['publicVerified']}
                continue
            if enabled and sent>=maximum:return {'event':'daily_limit','uploaded':sent}
            if not (folder/'manifest.json').exists():
                if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>config.get('maxStorageBytes',20*1024**3):return {'event':'storage_limit'}
                render(meta['id'],output,Path(config['clientWeb']).expanduser(),base,config.get('fps',30))
                if not enabled:return {'event':'prepared','replay':meta['id'],'uploadEnabled':False}
            elif not enabled:continue
            receipt=upload(folder,Path(config['token']).expanduser(),config['channelId'],config.get('privacy','public'))
            return {'event':'uploaded','replay':meta['id'],'url':receipt['url'],'publicVerified':receipt['publicVerified']}
        return {'event':'idle','uploadEnabled':enabled}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    result=run(json.loads(a.config.read_text()));atomic(Path(json.loads(a.config.read_text())['output']).expanduser()/'worker-status.json',result);print(json.dumps(result))
if __name__=='__main__':main()
