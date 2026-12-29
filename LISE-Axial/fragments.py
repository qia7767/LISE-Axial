"""Density-based fragment candidates for cylindrical impact and coupled-angular snapshots."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

def mesh(card,folded,frame):
    nr,nz=map(int,frame['shape'])
    r=frame['r'].reshape(nr,nz)[:,0]
    z=frame['z'].reshape(nr,nz)[0]
    radius=card['nr']*card['dr']
    half=card['nz']*card['dz']
    phi=frame['phi'] if 'phi' in frame else np.zeros(1)
    p=len(phi)
    np.testing.assert_allclose(phi,np.arange(p)*2*np.pi/p,atol=1.e-10)
    rho=frame['rho'].reshape(2,p,nr,nz)
    if folded:
        if p!=1 or abs(z[0])>1.e-10:raise ValueError('unexpected folded data')
        z=np.r_[-z[:0:-1],z]
        rho=np.concatenate((rho[..., :0:-1],rho),axis=-1)
    if not np.isfinite(rho).all() or np.min(rho)<-1.e-8:raise ValueError('density')
    nodes,wr=np.polynomial.legendre.leggauss(nr)
    np.testing.assert_allclose(r,(nodes+1)*radius/2,atol=1.e-10)
    dz=2*half/len(z)
    np.testing.assert_allclose(z,dz*(np.arange(len(z))+.5)-half,atol=1.e-10)
    angle,rr,zz=np.meshgrid(phi,r,z,indexing='ij')
    w=np.broadcast_to((wr*r*np.pi*radius*dz/p)[None,:,None],rr.shape)
    xyz=np.stack((rr*np.cos(angle),rr*np.sin(angle),zz),axis=-1)
    margin=np.minimum(radius-rr,half-abs(zz))
    np.testing.assert_allclose((rho*w).sum(axis=(1,2,3)),[2*card['N'],2*card['Z']],rtol=0,atol=1.e-5)
    return rho,w,xyz,margin

def periodic_labels(mask):
    # Face connectivity with a periodic seam in phi. One phi plane means complete rings.
    ids,k=label(mask)
    if len(mask)==1:return ids
    parent=np.arange(k+1)
    for a,b in np.unique(np.stack((ids[0],ids[-1]),axis=-1).reshape(-1,2),axis=0):
        if a and b and parent[a]!=parent[b]:
            parent[parent==parent[b]]=parent[a]
    return parent[ids]

def candidates(mesh_data,cut,min_mass,halo):
    rho,w,xyz,margin=mesh_data
    labels=periodic_labels(rho.sum(axis=0)>=cut)
    particles=rho*w
    mass=particles.sum(axis=0)
    sizes=np.bincount(labels.ravel(),weights=mass.ravel())
    keep=np.flatnonzero(sizes>=min_mass)
    keep=keep[keep>0]
    core=np.isin(labels,keep)
    assigned=np.where(core,labels,0)
    if halo>0 and core.any() and not core.all():
        dist,near=cKDTree(xyz[core]).query(xyz[~core])
        assigned[~core]=np.where(dist<=halo,labels[core][near],0)
    objects=[]
    axial=w.shape[0]==1
    for idx in keep:
        region=assigned==idx
        nz=particles[:,region].sum(axis=1)
        a=nz.sum()
        cm=(mass[region]@xyz[region])/a
        if axial:cm[:2]=0.
        rms=np.sqrt(mass[region]@np.sum((xyz[region]-cm)**2,axis=1)/a)
        objects.append(dict(N=nz[0],Z=nz[1],A=a,core_A=sizes[idx],xyz_fm=cm.tolist(),
                            rms_fm=rms,wall_fm=float(margin[labels==idx].min())))
    objects.sort(key=lambda f:tuple(f['xyz_fm'][::-1]))
    rest=particles[:,assigned==0].sum(axis=1)
    recovered=rest+sum((np.array([f['N'],f['Z']]) for f in objects),np.zeros(2))
    np.testing.assert_allclose(recovered,particles.sum(axis=(1,2,3)),atol=1.e-9,rtol=0)
    return dict(count=len(objects),objects=objects,unassigned_NZ=rest.tolist())

def classify(frames,window=3,margin=1.,mass_tol=.5):
    # Require a resolved encounter and subsequent, persistent outward motion.
    if window<3 or mass_tol<0 or margin<0:raise ValueError('fragment window or tolerance')
    result=dict(status='undetermined',accepted=[])
    if not frames:return result
    t=np.array([f['time'] for f in frames])
    if not np.isfinite(t).all() or np.any(np.diff(t)<=0):raise ValueError('time order')
    def coords(f):return np.array([x['xyz_fm'] for x in f['objects']])
    count=frames[-1]['count']
    if count==1:
        result['status']='connected'
        return result
    if count==0 or len(frames)<window+1:return result
    tail=frames[-window:]
    if any(f['count']!=count for f in tail):return result
    if min(x['wall_fm'] for f in tail for x in f['objects'])<margin:
        result['status']='near_wall'
        return result
    track=[tail[0]['objects']]
    for f in tail[1:]:
        x=np.array([o['xyz_fm'] for o in track[-1]])
        _,perm=linear_sum_assignment(np.linalg.norm(x[:,None]-coords(f),axis=2))
        track.append([f['objects'][i] for i in perm])
    cm=np.array([[o['xyz_fm'] for o in group] for group in track])
    i,j=np.triu_indices(count,1)
    distances=np.linalg.norm(cm[:,i]-cm[:,j],axis=2)
    dt=np.diff(t[-window:])
    speeds=np.diff(distances,axis=0)/dt[:,None]
    result.update(pair_distances_fm=distances[-1].tolist(),last_relative_speeds_c=speeds[-1].tolist())
    if np.all(speeds<0):
        result['status']='approaching'
        return result
    if not np.all(speeds>1.e-4):return result
    # Also allow a grazing encounter with a measured turning point and no contact.
    before=frames[:-window+1]
    encounter=any(f['count']==1 for f in before)
    if count==2 and all(f['count']==2 for f in before):
        d=np.array([np.linalg.norm(coords(f)[0]-coords(f)[1]) for f in before])
        encounter=encounter or d[0]-d.min()>.25
    if not encounter:return result
    numbers=np.array([[[o['N'],o['Z'],o['A']] for o in group] for group in track])
    if np.ptp(numbers,axis=0).max()>mass_tol:
        result['status']='changing_mass'
        return result
    dt0=t[-window:]-np.mean(t[-window:])
    velocity=np.einsum('i,ijk->jk',dt0,cm)/(dt0@dt0)
    result.update(status='outgoing_candidates',
                  accepted=[dict(o,velocity_c=v.tolist()) for o,v in zip(track[-1],velocity)])
    return result

def load_segments(folders):
    files=[]
    initial=None
    for folder in folders:
        meta=json.loads((folder/'summary.json').read_text())
        frames=sorted((int(p.stem[7:]),p) for p in folder.glob('density*.npz'))
        if (not frames or frames[-1][0]!=meta['start']+meta['steps']
                or frames[0][0]!=meta['start']):raise ValueError('missing snapshot at segment boundary')
        if initial is None:
            initial=meta
        else:
            if (not initial.get('seed_sha256') or any(initial[k]!=meta[k] for k in
                    ('card','seed_sha256','method','dt','folded')) or files[-1][0]!=frames[0][0]):
                raise ValueError('incompatible restart')
            with np.load(files[-1][1]) as left,np.load(frames[0][1]) as right:
                for key in ('r','z','rho','shape'):
                    np.testing.assert_allclose(left[key],right[key],rtol=0,atol=1.e-10)
            frames=frames[1:]
        files.extend(frames)
    return initial,files

def analyze(folder,cuts=(.02,.03,.04),window=3,min_mass=2.,halo=2.,margin=1.,mass_tol=.5,continuations=()):
    if (len(cuts)<1 or len(set(cuts))!=len(cuts) or min(cuts)<=0 or min_mass<=0
            or halo<0 or not np.isfinite([*cuts,min_mass,halo,margin,mass_tol]).all()):
        raise ValueError('invalid thresholds')
    meta,files=load_segments([folder,*continuations])
    history={cut:[] for cut in cuts}
    for step,path in files:
        with np.load(path) as data:mesh_data=mesh(meta['card'],meta['folded'],data)
        for cut in cuts:
            history[cut].append(dict(time=step*meta['dt'],**candidates(mesh_data,cut,min_mass,halo)))
    tests=[dict(cut=cut,**classify(f,window,margin,mass_tol),frames=f) for cut,f in history.items()]
    categories={(test['status'],test['frames'][-1]['count']) for test in tests}
    status=tests[0]['status'] if len(categories)==1 else 'threshold_sensitive'
    accepted=[]
    if status=='outgoing_candidates':
        reference=sorted(tests,key=lambda x:x['cut'])[len(tests)//2]['accepted']
        def positions(objects):return np.array([o['xyz_fm'] for o in objects])
        matched=[]
        for test in tests:
            ids=test['accepted']
            _,order=linear_sum_assignment(np.linalg.norm(positions(reference)[:,None]-positions(ids),axis=2))
            matched.append([ids[k] for k in order])
        for chosen,group in zip(reference,zip(*matched)):
            spread={k:float(np.ptp([obj[k] for obj in group])) for k in ('N','Z','A')}
            if max(spread.values())>mass_tol:
                status='threshold_sensitive'
                accepted=[]
                break
            accepted.append(dict(chosen,threshold_spread=spread))
    return dict(status=status,accepted=accepted,window=window,min_core_A=min_mass,halo_fm=halo,
                min_wall_fm=margin,mass_tolerance=mass_tol,tests=tests)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--cuts',type=float,nargs='+',default=[.02,.03,.04])
    p.add_argument('--window',type=int,default=3)
    p.add_argument('--min-mass',type=float,default=2.)
    p.add_argument('--halo',type=float,default=2.)
    p.add_argument('--margin',type=float,default=1.)
    p.add_argument('--mass-tol',type=float,default=.5)
    p.add_argument('--continuation',type=Path,action='append',default=[])
    a=p.parse_args()
    report=analyze(a.folder,a.cuts,a.window,a.min_mass,a.halo,a.margin,a.mass_tol,a.continuation)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['status'])
