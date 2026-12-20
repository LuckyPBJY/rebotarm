"""Local read-only HDF5 viewer. No control, SDK, camera or model imports."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlparse

import h5py
import numpy as np

ASSETS = Path(__file__).with_name('viewer_assets')
CAMERAS = ('base_camera', 'wrist_camera')
NUMERIC = {
    'obs/joints/qpos': 7, 'obs/joints/qvel': 7, 'obs/joints/qtau': 7,
    'obs/eef': 8, 'action/joints/qpos': 7, 'action/eef': 8,
}


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


class Episodes:
    def __init__(self, paths):
        self.paths = tuple(paths)
        self.cache = {}
        self.lock = threading.RLock()

    def path(self, episode):
        # Only CLI-selected files are readable; API paths are never accepted.
        if episode < 0 or episode >= len(self.paths):
            raise ValueError('未知 episode')
        return self.paths[episode]

    def catalog(self):
        return [dict(id=i, name=p.name, session=p.parent.name,
                     path=str(p), size_mb=round(p.stat().st_size/1024**2, 2))
                for i, p in enumerate(self.paths)]

    def data(self, episode):
        path = self.path(episode)
        version = (path.stat().st_mtime_ns, path.stat().st_size)
        with self.lock:
            if episode in self.cache and self.cache[episode][0] == version:
                return self.cache[episode][1]
            result = self._read(path, episode)
            self.cache[episode] = (version, result)
            return result

    def _read(self, path, episode):
        with h5py.File(path, 'r') as file:
            if 'obs/joints/qpos' not in file:
                raise ValueError('当前查看器需要 obs/joints/qpos 分组格式')
            n = len(file['obs/joints/qpos'])
            arrays = {}
            for field, width in NUMERIC.items():
                if field not in file or not isinstance(file[field], h5py.Dataset):
                    raise ValueError(f'缺少字段：{field}')
                arrays[field] = file[field][:]
                if arrays[field].shape != (n, width):
                    raise ValueError(f'{field} 维度或行数不一致')
            fields = []
            file.visititems(lambda name, obj: fields.append(dict(
                name=name, shape=list(obj.shape), dtype=str(obj.dtype)))
                if isinstance(obj, h5py.Dataset) else None)
            for camera in CAMERAS:
                key = f'obs/images/{camera}'
                if key not in file or file[key].shape != (n,):
                    raise ValueError(f'{key} 缺失或行数不一致')
            timed = 't_mono_ns' in file
            stamps = file['t_mono_ns'][:] if timed else None
            if timed and (stamps.shape != (n,) or not np.issubdtype(stamps.dtype, np.integer)):
                raise ValueError('t_mono_ns 必须为整数一维数组且行数一致')
            t = ((stamps-stamps[0])*1e-9 if n else np.array([])) if timed else np.arange(n, dtype=float)
            intervals = np.diff(t)
            gaps = []
            if timed:
                for i in np.flatnonzero(intervals > .1):
                    gaps.append(dict(previous=int(i), next=int(i+1), start=float(t[i]),
                                     end=float(t[i+1]), duration=float(intervals[i])))
            cuts = [g['next'] for g in gaps]
            segments = [dict(first=a, last=b-1, rows=b-a,
                             start=float(t[a]), end=float(t[b-1]))
                        for a, b in zip([0]+cuts, cuts+[n]) if b > a]
            oq, aq = arrays['obs/joints/qpos'], arrays['action/joints/qpos']
            events = [dict(kind='gap', index=g['next'], time=g['end'],
                           previous=g['previous'], duration=g['duration'],
                           title=f"缺少采样 {g['duration']:.2f} 秒") for g in gaps]
            if n > 1:
                steps = np.degrees(np.diff(aq[:, :6], axis=0))
                valid = (intervals <= .1) & (intervals > 0) if timed else np.ones(n-1, bool)
                candidates = np.flatnonzero(valid & (np.max(abs(steps), axis=1) >= 5))
                groups = []
                for i in candidates:
                    if groups and t[i]-t[groups[-1][-1]] <= (.15 if timed else 1):
                        groups[-1].append(int(i))
                    else:
                        groups.append([int(i)])
                for group in groups:
                    i = max(group, key=lambda j: float(np.max(abs(steps[j]))))
                    joint = int(np.argmax(abs(steps[i])))
                    events.append(dict(kind='action', index=i+1, previous=i, time=float(t[i+1]),
                                       joint=joint+1, delta=float(steps[i,joint]),
                                       interval_ms=float(intervals[i]*1000) if timed else None,
                                       title=f'J{joint+1} 目标变化 {steps[i,joint]:+.2f}°'))
                for i in np.flatnonzero(np.diff(aq[:, -1]) != 0)+1:
                    events.append(dict(kind='gripper', index=int(i), time=float(t[i]),
                                       closed=bool(aq[i,-1]),
                                       title='夹爪意图：闭合' if aq[i,-1] else '夹爪意图：张开'))
            events.sort(key=lambda event: event['time'])
            nonfinite = sum(int(np.count_nonzero(~np.isfinite(a))) for a in arrays.values())
            result = dict(
                meta=dict(id=episode, name=path.name, session=path.parent.name, path=str(path),
                          rows=n, size_mb=round(path.stat().st_size/1024**2,2), fields=fields,
                          timed=timed, duration=float(t[-1]) if n else 0.,
                          interval_ms=float(np.median(intervals)*1000) if timed and len(intervals) else None,
                          rate_hz=float((n-1)/t[-1]) if timed and n>1 and t[-1]>0 else None,
                          monotonic=bool(np.all(intervals>0)) if timed else None,
                          nonfinite=nonfinite, gap_count=len(gaps),
                          max_gap=max((g['duration'] for g in gaps),default=0.)),
                time=t.tolist(), gaps=gaps, segments=segments, events=events,
                series=dict(obs_qpos=np.degrees(oq[:,:6]).tolist(),
                            action_qpos=np.degrees(aq[:,:6]).tolist(),
                            obs_qvel=arrays['obs/joints/qvel'][:,:6].tolist(),
                            obs_qtau=arrays['obs/joints/qtau'][:,:6].tolist(),
                            obs_pos=(arrays['obs/eef'][:,:3]*1000).tolist(),
                            action_pos=(arrays['action/eef'][:,:3]*1000).tolist(),
                            obs_quat=arrays['obs/eef'][:,3:7].tolist(),
                            action_quat=arrays['action/eef'][:,3:7].tolist(),
                            obs_gripper=oq[:,-1].tolist(), action_gripper=aq[:,-1].tolist()),
            )
            return clean_json(result)

    def frame(self, episode, camera, index):
        path = self.path(episode)
        if camera not in CAMERAS:
            raise ValueError('未知相机')
        with self.lock, h5py.File(path,'r') as file:
            ds = file[f'obs/images/{camera}']
            if index < 0 or index >= len(ds):
                raise ValueError('帧序号超出范围')
            return ds[index].tobytes()


class Handler(BaseHTTPRequestHandler):
    def __init__(self,*args,episodes,**kwargs):
        self.episodes=episodes
        super().__init__(*args,**kwargs)

    def respond(self, data, mime, status=200):
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(data)))
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Cache-Control','no-cache')
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass

    def do_GET(self):
        target=urlparse(self.path);query=parse_qs(target.query)
        try:
            if target.path.startswith('/api/'):
                if target.path=='/api/episodes':
                    result=self.episodes.catalog()
                else:
                    episode=int(query.get('episode',['0'])[0])
                    if target.path=='/api/data':result=self.episodes.data(episode)
                    elif target.path=='/api/frame':
                        data=self.episodes.frame(episode,query.get('camera',[''])[0],int(query.get('index',['-1'])[0]))
                        self.respond(data,'image/jpeg');return
                    else:
                        self.respond(b'Not found','text/plain',404);return
                self.respond(json.dumps(result,ensure_ascii=False,allow_nan=False).encode(),
                             'application/json; charset=utf-8');return
            asset={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}.get(target.path)
            if not asset:
                self.respond(b'Not found','text/plain',404);return
            self.respond((ASSETS/asset).read_bytes(),mimetypes.guess_type(asset)[0]+'; charset=utf-8')
        except (ValueError,KeyError,OSError) as error:
            self.respond(json.dumps({'error':str(error)},ensure_ascii=False).encode(),
                         'application/json; charset=utf-8',400)

    def log_message(self,fmt,*args):
        # Frame requests are frequent. Keep console output actionable.
        if len(args)>1 and str(args[1]) not in ('200','304'):
            super().log_message(fmt,*args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path,help='Saved .h5 files or session directories')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    paths=[]
    for path in args.paths:
        selected=sorted(path.glob('ep_*.h5')) if path.is_dir() else [path]
        for item in selected:
            item=item.resolve()
            if not item.is_file() or item.suffix!='.h5':parser.error(f'不是已保存的H5文件：{item}')
            if item not in paths:paths.append(item)
    if not paths:parser.error('没有找到H5文件')
    server=ThreadingHTTPServer((args.host,args.port),partial(Handler,episodes=Episodes(paths)))
    print(f'Episode viewer: http://{args.host}:{server.server_port}',flush=True)
    print('Read-only HDF5 access; no robot/camera connection.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
