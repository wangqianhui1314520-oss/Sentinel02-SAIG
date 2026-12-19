from localweb import *
from uuid import uuid4
import analysis,vision,math,zipfile,numpy as np,cv2
lock=threading.Lock()
sessions={}
ARCH=DATA/'archive';ARCH.mkdir(exist_ok=True,parents=True)
IMG_EXT=('.jpg','.jpeg','.png','.webp')
MIME={'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png','.webp':'image/webp'}
def natkey(s):return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)',s)]
with db() as c:
    c.execute('create table if not exists review(id integer primary key, ts text, camera text, captured text, label text, note text, result text, image blob)')
def create_cfg(d):
    for key,lo,hi in [('interval',.1,600),('confidence',.05,.95),('size',0,100),('speed',1,300),('radius',.02,1),('rise',1,999),('dwell',.5,3600),('window',1,3600),('minimum',2,999)]:
        if not lo<=float(d[key])<=hi:raise ValueError('参数超出范围：'+key)
    for name in ('roi','exclude'):
        p=d[name]
        if not 3<=len(p)<=32 or not all(len(pt)==2 and all(0<=x<=1 for x in pt) for pt in p) or cv2.contourArea(np.array(p,np.float32))<.0001:raise ValueError('区域至少需要三个有效顶点')
    w=d.get('walk')
    if w is not None:
        if not isinstance(w,list) or (w and (not 3<=len(w)<=32 or not all(isinstance(pt,list) and len(pt)==2 and all(0<=x<=1 for x in pt) for pt in w) or cv2.contourArea(np.array(w,np.float32))<.0001)):raise ValueError('步行区至少需要三个有效顶点')
    datetime.fromisoformat(d['stamp'])
    return d
def api(path,d):
    if d is None:
        if path=='/api/info':
            return {**CFG,'demo':sorted(f.name for f in (BASE/'demo').glob('*') if f.suffix.lower() in ('.jpg','.png','.jpeg'))}
        if path=='/api/log':
            with db() as c:return [dict(r) for r in c.execute('select id, ts,camera,captured,label,note,result from review order by id desc limit 200')]
        if path.startswith('/api/photo/'):
            with db() as c:return c.execute('select image from review where id=?',(int(path.split('/')[-1]),)).fetchone()[0]
        if path.startswith('/api/archive-file/'):
            parts=path.split('/')
            if len(parts)!=5:raise ValueError('路径不符')
            token,name=parts[3],parts[4]
            if not re.fullmatch(r'[0-9a-f]{32}',token) or name in ('.','..') or '/' in name or '\\' in name:raise ValueError('路径不符')
            f=ARCH/token/name
            if f.suffix.lower() not in IMG_EXT or not f.is_file():raise ValueError('整包图片不存在')
            return (f.read_bytes(),MIME[f.suffix.lower()])
    elif path=='/api/archive':
        with zipfile.ZipFile(io.BytesIO(d)) as z:
            names=[n for n in z.namelist() if not n.endswith('/') and '__MACOSX' not in n and Path(n).suffix.lower() in IMG_EXT]
            names=sorted(names,key=natkey)
            if not names:raise ValueError('整包内没有 jpg/png/webp 图片')
            if len(names)>120:raise ValueError('整包最多 120 张图片')
            token=uuid4().hex;out=ARCH/token;out.mkdir(parents=True,exist_ok=True)
            total=0;kept=[]
            for n in names:
                data=z.read(n)
                if len(data)>20*1024**2:continue
                total+=len(data)
                if total>300*1024**2:raise ValueError('整包解压后总量 ≤300MB')
                vision._decode(data)
                base=Path(n).name
                (out/base).write_bytes(data);kept.append(base)
            if not kept:raise ValueError('整包图片均超过单张 20MB 上限')
            return {'token':token,'files':kept}
    elif path=='/api/new':
        with lock:
            if len(sessions)>=8:sessions.pop(next(iter(sessions)))
            sid=uuid4().hex
            sessions[sid]=dict(cfg=create_cfg(d),state={},i=0)
            return {'id':sid}
    elif path.startswith('/api/frame/'):
        sid,i=path.split('/')[-2:]
        with lock:
            batch=sessions.get(sid)
            if not batch or int(i)!=batch['i'] or batch['i']>=120:raise ValueError('批次已结束或次序错误，请重试')
            t0=time.perf_counter()
            im=vision._decode(d)
            cfg=batch['cfg']
            independent=cfg.get('independent',False) or ID=='06'
            if not independent and im.shape!=batch.setdefault('shape',im.shape):raise ValueError('连续图组请使用同机位、同尺寸图片。')
            t=int(i)*cfg['interval']
            result=analysis.step(ID,im,{} if independent else batch['state'],t,cfg)
            result.update(ms=round(1000*(time.perf_counter()-t0)),t=t)
            batch['i']+=1
            return json.loads(json.dumps(result,default=lambda x:x.item()))
    elif path=='/api/record':
        if d['result'] not in ['确认','误报','证据不足','已处置']:raise ValueError('复核类型错误')
        with db() as c:
            cursor=c.execute('insert into review(ts,camera,captured,label,note,result,image) values (?,?,?,?,?,?,?)',(stamp(),d['camera'][:48],d['captured'][:30],d['label'][:260],d['note'][:300],d['result'],picture(d['image'])))
            return {'id':cursor.lastrowid}
    raise ValueError('请求类型不符')
if __name__=='__main__':serve(api)
