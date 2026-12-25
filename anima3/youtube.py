"""Explicit YouTube channel authorization and crash-resumable, duplicate-safe uploads."""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
from pathlib import Path
import re
import time
import urllib.parse
from .video import atomic

SCOPES=['https://www.googleapis.com/auth/youtube.upload','https://www.googleapis.com/auth/youtube.readonly']
API='https://www.googleapis.com/youtube/v3'
UPLOAD='https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status'
CHUNK=8*1024*1024


@contextlib.contextmanager
def job_lock(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with (directory/'.job.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This job is already running') from None
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)


def authenticated(token):
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import AuthorizedSession, Request
    credentials=Credentials.from_authorized_user_file(str(token),SCOPES)
    if not credentials.valid:
        if not credentials.refresh_token:raise RuntimeError('Authorize this channel again')
        credentials.refresh(Request());atomic(token,json.loads(credentials.to_json()),private=True)
    return AuthorizedSession(credentials)


def request(session,method,url,**kwargs):
    # Upload session URLs are bearer-like capabilities: never print them in errors.
    try:return session.request(method,url,timeout=90,allow_redirects=False,**kwargs)
    except Exception:raise RuntimeError('YouTube request interrupted. Resume the same job; do not start a new upload.') from None


def require(response,statuses=(200,201)):
    if response.status_code not in statuses:
        reason=''
        try:reason=response.json().get('error',{}).get('errors',[{}])[0].get('reason','')
        except (ValueError,TypeError,IndexError):pass
        reason=re.sub(r'[^a-zA-Z0-9_-]','',str(reason))[:60]
        raise RuntimeError(f'YouTube API HTTP {response.status_code} {reason}')
    return response.json()


def verify_channel(session,channel_id):
    if not re.fullmatch(r'UC[A-Za-z0-9_-]{22}',channel_id):raise ValueError('Provide the exact UC... channel ID')
    items=require(request(session,'GET',API+'/channels',params={'part':'snippet','mine':'true'})).get('items',[])
    if len(items)!=1 or items[0]['id']!=channel_id:raise RuntimeError('Authorized channel does not match the configured upload channel')
    return items[0]['snippet']['title']


def session_url(value):
    u=urllib.parse.urlsplit(value)
    if u.scheme!='https' or u.hostname!='www.googleapis.com' or u.username or u.port or u.path!='/upload/youtube/v3/videos':
        raise ValueError('Invalid saved YouTube upload session')
    return value


def progress(response,total):
    if response.status_code in (200,201):return total,require(response)
    if response.status_code==404:raise RuntimeError('Upload session expired. Reconcile the channel in YouTube Studio before resetting this job to avoid duplicates.')
    if response.status_code!=308:require(response)
    span=response.headers.get('Range')
    if span is None:return 0,None
    m=re.fullmatch(r'bytes=0-(\d+)',span)
    if not m or int(m[1])>=total:raise ValueError('Invalid YouTube resume offset')
    return int(m[1])+1,None


def verify_video(session,video_id,channel,privacy):
    items=require(request(session,'GET',API+'/videos',params={'id':video_id,'part':'snippet,status,processingDetails'})).get('items',[])
    if len(items)!=1:raise RuntimeError('Uploaded video is not visible to its channel yet; retry verification')
    v=items[0]
    if v['snippet']['channelId']!=channel:raise RuntimeError('Unexpected channel on uploaded video')
    actual=v['status'].get('privacyStatus');processing=v.get('processingDetails',{}).get('processingStatus',v['status'].get('uploadStatus'))
    return {'actualPrivacy':actual,'requestedPrivacy':privacy,'processing':processing,'publicVerified':actual=='public' and processing in ('succeeded','processed')}


def upload(directory,token,channel_id,privacy='public',session=None,sleep=time.sleep):
    directory=Path(directory)
    if privacy not in ('public','unlisted','private'):raise ValueError('Invalid privacy setting')
    with job_lock(directory):
        manifest=json.loads((directory/'manifest.json').read_text());video=directory/'video.mp4'
        digest=hashlib.sha256(video.read_bytes()).hexdigest()
        if manifest.get('renderComplete') is not True or digest!=manifest.get('videoSha256'):raise ValueError('Video is incomplete or differs from the verified render')
        session=session or authenticated(token);verify_channel(session,channel_id)
        state_file=directory/'youtube-upload.json';state=json.loads(state_file.read_text()) if state_file.exists() else {}
        if state and (state.get('channelId')!=channel_id or state.get('videoSha256')!=digest or state.get('privacy')!=privacy):raise ValueError('Upload job changed; do not reuse its resume state')
        if not state:
            meta=json.loads((directory/'youtube.json').read_text());body={'snippet':meta['snippet'],'status':dict(meta['status'],privacyStatus=privacy)}
            response=request(session,'POST',UPLOAD,json=body,headers={'X-Upload-Content-Length':str(video.stat().st_size),'X-Upload-Content-Type':'video/mp4'})
            if response.status_code!=200:require(response)
            uri=session_url(response.headers.get('Location',''))
            state={'schema':1,'channelId':channel_id,'videoSha256':digest,'privacy':privacy,'session':uri,'startedUtc':dt.datetime.now(dt.timezone.utc).isoformat()}
            atomic(state_file,state,private=True)
        if not state.get('videoId'):
            uri=session_url(state['session']);total=video.stat().st_size
            offset,result=progress(request(session,'PUT',uri,headers={'Content-Length':'0','Content-Range':f'bytes */{total}'}),total)
            retries=0
            with video.open('rb') as data:
                while result is None:
                    if offset>=total:raise RuntimeError('Upload outcome is uncertain; retain this job for reconciliation')
                    data.seek(offset);chunk=data.read(CHUNK)
                    try:
                        response=request(session,'PUT',uri,data=chunk,headers={'Content-Type':'video/mp4','Content-Length':str(len(chunk)),'Content-Range':f'bytes {offset}-{offset+len(chunk)-1}/{total}'})
                        if response.status_code in (429,500,502,503,504):raise RuntimeError('Temporary upload error')
                    except RuntimeError:
                        retries+=1
                        if retries>5:raise RuntimeError('Upload paused after repeated network errors; resume this same job') from None
                        sleep(min(30,2**retries))
                        response=request(session,'PUT',uri,headers={'Content-Length':'0','Content-Range':f'bytes */{total}'})
                    next_offset,result=progress(response,total)
                    if next_offset==offset and result is None:
                        retries+=1
                        if retries>5:raise RuntimeError('Upload made no progress; resume later')
                    else:retries=0
                    offset=next_offset
            if not re.fullmatch(r'[A-Za-z0-9_-]{11}',str(result.get('id',''))):raise RuntimeError('Missing completed video ID; retain resume state')
            state.update(videoId=result['id'],uploadedUtc=dt.datetime.now(dt.timezone.utc).isoformat());atomic(state_file,state,private=True)
        # Persist the ID before thumbnail/processing checks; a retry never inserts another video.
        verification=verify_video(session,state['videoId'],channel_id,privacy);state.update(verification);atomic(state_file,state,private=True)
        if not state.get('thumbnailSet'):
            response=request(session,'POST','https://www.googleapis.com/upload/youtube/v3/thumbnails/set',params={'videoId':state['videoId']},data=(directory/'thumbnail.jpg').read_bytes(),headers={'Content-Type':'image/jpeg'})
            state['thumbnailSet']=response.status_code==200
            state['thumbnailStatus']=response.status_code;atomic(state_file,state,private=True)
        public={k:v for k,v in state.items() if k!='session'};public['url']='https://www.youtube.com/watch?v='+state['videoId']
        atomic(directory/'youtube-receipt.json',public);return public


def authorize(client_secrets,token):
    from google_auth_oauthlib.flow import InstalledAppFlow
    flow=InstalledAppFlow.from_client_secrets_file(str(client_secrets),SCOPES)
    credentials=flow.run_local_server(host='127.0.0.1',port=0,open_browser=True,access_type='offline',prompt='consent',timeout_seconds=300)
    atomic(token,json.loads(credentials.to_json()),private=True)
    items=require(request(authenticated(token),'GET',API+'/channels',params={'part':'snippet','mine':'true'})).get('items',[])
    print(json.dumps({'channels':[{'id':c['id'],'title':c['snippet']['title']} for c in items]},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('authorize');a.add_argument('--client-secrets',type=Path,required=True);a.add_argument('--token',type=Path,required=True)
    u=sub.add_parser('upload');u.add_argument('directory',type=Path);u.add_argument('--token',type=Path,required=True);u.add_argument('--channel-id',required=True);u.add_argument('--privacy',choices=['public','unlisted','private'],default='public')
    args=p.parse_args()
    if args.command=='authorize':authorize(args.client_secrets,args.token)
    else:print(json.dumps(upload(args.directory,args.token,args.channel_id,args.privacy),ensure_ascii=False))
if __name__=='__main__':main()
