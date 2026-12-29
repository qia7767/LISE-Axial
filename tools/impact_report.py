"""Audit sampled head-on histories, compare time steps and make diagnostic plots."""
from pathlib import Path
import json
import csv
import sys
import numpy as np

CASES=['run16','run20','pi','half']
BENCH=['time-cpu','time-eager','time-graph','time-batch']


def read(folder):
    m=json.loads((folder/'summary.json').read_text())
    x=np.loadtxt(folder/'trace.dat')
    if x.ndim!=2 or x.shape[1]!=17 or not np.isfinite(x).all():
        raise ValueError(folder)
    np.testing.assert_allclose(x[[0,-1],0],m['dt']*np.array([m['start'],m['start']+m['steps']]))
    assert (np.diff(x[:,0])>0).all()
    np.testing.assert_allclose(x[:,4:6]+x[:,6:8],x[:,1:3],atol=1e-9)
    np.testing.assert_allclose(x[:,9]-x[:,8],x[:,10],atol=1e-9)
    np.testing.assert_allclose(x[0,1:3],[2*m['card']['N'],2*m['card']['Z']],atol=1e-7)
    delta=abs(x[:,1:4]-x[0,1:4]).max(axis=0)
    np.testing.assert_allclose(delta,m['drift'],atol=1e-11)
    if max(delta[:2])>1e-6 or delta[2]>.01 or m['projector']>1e-4:
        raise ValueError('Check conservation '+str(folder))
    return m,x


def audit(base):
    data={k:read(base/k) for k in CASES+BENCH}
    results={}
    for name in CASES:
        meta,x=data[name]
        row=dict(steps=meta['steps'],dt=meta['dt'],end=x[-1,0],seconds=meta['seconds'],
                 rss_MiB=meta['rss_MiB'],NZE_drift=meta['drift'],projector=meta['projector'],
                 E0=x[0,3],min_sep=x[:,10].min(),min_sep_t=x[x[:,10].argmin(),0],
                 final_sep=x[-1,10],max_center=x[:,11].max(),final_center=x[-1,11],
                 max_center_t=x[x[:,11].argmax(),0],edge_max=x[:,13].max())
        # 0.08 fm^-3 marks the first crossing of a fixed diagnostic level.
        over=np.flatnonzero(x[:,11]>=.08)
        row['first_center_008']=float(x[over[0],0]) if len(over) else None
        results[name]=row
    for case in ('pi','half'):
        a,b=data['run20'][1],data[case][1]
        np.testing.assert_allclose(a[:,0],b[:,0])
        err=np.max(abs(a-b),axis=0)
        results[case]['max_change_vs_run20']=dict(separation=err[10],center=err[11],Q20=err[14],energy=err[3])
    assert data['run20'][0]['seed_sha256']==data['half'][0]['seed_sha256']
    for case in CASES:
        m,x=data[case]
        if not np.allclose(x[:,0],np.arange(241)) or m['start']!=0:
            raise ValueError('expected complete 240 fm/c record')
        for t in range(0,241,20):
            with np.load(base/case/('density%d.npz'%round(t/m['dt']))) as f:
                j=np.argmin(f['r']+abs(f['z']))
                np.testing.assert_allclose(f['rho'][:,j].sum(),x[t,11],atol=1e-10)
    for case,reference in [('half','half20'),('pi','fullpi'),('run20','phase0')]:
        if (base/reference/'trace.dat').exists():
            a=data[case][1]
            b=np.loadtxt(base/reference/'trace.dat')
            indices=np.rint(b[:,0]).astype(int)
            mask=np.isclose(b[:,0],indices)
            np.testing.assert_allclose(a[indices[mask]],b[mask],rtol=1.e-9,atol=1.e-9)
    for mode in BENCH:
        m,x=data[mode]
        assert m['seed_sha256']==data['run20'][0]['seed_sha256']
        np.testing.assert_allclose(x,data['time-cpu'][1],rtol=1e-10,atol=1e-9)
        results[mode]={k:m[k] for k in ['steps','total_s','advance_s','setup_s','save_s','s_per_step']}
    return data,results


def plots(out,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors=['#185487','#008478','#bf5421']
    labels=['O-16 + O-16','O-20 + O-20','O-20 + O-20, phase π']
    fig,axes=plt.subplots(2,2,figsize=(11,6.6),layout='constrained',sharex=True)
    for ax,col,title in zip(axes.flat,[10,11,14,3],
                ['Half-box centroid distance (fm)','Central density (fm⁻³)','Mass quadrupole (fm²)','Energy change (eV)']):
        for name,color,label in zip(CASES,colors,labels):
            x=data[name][1]
            y=x[:,col] if col!=3 else 1e6*(x[:,col]-x[0,col])
            ax.plot(x[:,0],y,color=color,label=label,lw=1.7,ls='--' if name=='pi' else '-')
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xlim(0,data['run16'][1][-1,0])
        ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    for a in axes[-1]:a.set_xlabel('Time (fm/c)')
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle('LISE-Axial   /   Head-on TDHFB   /   15 × 30 fm',weight='bold')
    fig.savefig(out/'histories.png',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(3,5,figsize=(14,5.3),layout='constrained')
    for axs,name,label in zip(axes,CASES,['O-16','O-20','O-20, π']):
        for ax,t in zip(axs,[0,80,120,180,240]):
            i=round(t/data[name][0]['dt'])
            with np.load(out/name/('density%d.npz'%i)) as fd:
                shape=tuple(fd['shape'])
                r=fd['r'].reshape(shape)[:,0]
                z=fd['z'].reshape(shape)[0]
                rho=fd['rho'].sum(axis=0).reshape(shape)
            if data[name][0]['folded']:
                z=np.r_[-z[:0:-1],z]
                rho=np.hstack((rho[:,:0:-1],rho))
            # Mirror only the physical cylindrical coordinate, without image warping.
            rr=np.r_[-r[::-1],r]
            density=np.vstack((rho[::-1],rho))
            levels=np.linspace(0,.21,64)
            m=ax.contourf(z,rr,density,levels=levels,cmap='inferno',extend='max')
            ax.contour(z,rr,density,levels=[.08],colors=['white'],linewidths=.6)
            ax.set(aspect='equal',xticks=[],yticks=[])
            if name=='run16':ax.set_title('%d fm/c'%t)
        axs[0].set_ylabel(label,weight='bold')
    fig.suptitle('Total density   /   z horizontal, ±r vertical   /   white contour at 0.08 fm⁻³',weight='bold')
    fig.colorbar(m,ax=axes,label='fm⁻³',ticks=[0,.05,.10,.15,.20],shrink=.8)
    fig.savefig(out/'densities.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    folder=Path(sys.argv[1])
    data,result=audit(folder)
    (folder/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (folder/'trajectories.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow(['case','dt_fm_c','t_fm_c','N','Z','E_MeV','NL','ZL','NR','ZR',
                         'zL_fm','zR_fm','separation_fm','center_fm-3','core_fm-3',
                         'edge_particles','Q20_fm2','gap_n_MeV','gap_p_MeV'])
        for case in CASES:
            meta,rows=data[case]
            writer.writerows([case,meta['dt'],*row] for row in rows)
    plots(folder,data)
