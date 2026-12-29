"""Check complete runs, report fixed-box differences and measured resources."""
import hashlib, json, csv, sys
from pathlib import Path
import numpy as np
from impact_report import read

ROOT=Path(__file__).resolve().parents[1]
KEYS=[(a,n) for n in (6,8,10,12) for a in (16,20)]

def get(p):
    return json.loads(p.read_text()) if p.is_file() else {}

def common_grid(n):
    # Products of two standing waves are cosines. Reflection leaves even
    # harmonics only. Evaluate the same finite series on a finer common mesh.
    nz=4*n
    z=30*np.arange(nz+1)/(2*nz+1)
    modes=np.arange(nz+1)*(2*np.pi/30)
    zz=30*np.arange(97)/193
    interp_z=np.linalg.solve(np.cos(np.outer(z,modes)).T,np.cos(np.outer(modes,zz)))
    r,_=np.polynomial.legendre.leggauss(3*n+6)
    rr,w=np.polynomial.legendre.leggauss(84)
    def v(x):return np.polynomial.legendre.legvander(x,len(r)-1)
    interp_r=np.linalg.solve(v(r).T,v(np.r_[-1.,rr]).T).T
    weights=np.outer(2*np.pi*3.75**2*(rr+1)*w,(30/193)*np.where(zz==0,1.,2.))
    def project(f):
        np.testing.assert_allclose(f['z'].reshape(len(r),-1)[0],z,atol=1.e-11)
        np.testing.assert_allclose(f['r'].reshape(len(r),-1)[:,0],(r+1)*3.75,atol=1.e-11)
        return interp_r @ f['rho'].sum(axis=0).reshape(len(r),-1) @ interp_z
    return project,weights

def audit(base):
    series={}
    previous={}
    rows={}
    for a,n in KEYS:
        name=f'O{a}-r{n}'
        d=base/name
        c=get(ROOT/'LISE-TESTS/impact/space'/(name+'.json'))
        expected=dict(N=a-8,Z=8,nr=n,nz=2*n,dr=7.5/n,dz=7.5/n,regulator='legacy',
                      wave_number=.22,pair_phase=[0,0],steps=1200,dt=.2)
        if c!=expected:raise ValueError(name+' card mismatch')
        row=rows[a,n]=dict(case=name,nr=n,dr=7.5/n,nz=4*n,dz=7.5/n,status='等待初态')
        seed=get(d/'seed.json')
        if not seed:continue
        prep=get(d/'prep.json')
        digests=[x.split()[0] for x in (d/'seed.sha256').read_text().splitlines()]
        assert hashlib.sha256((d/'seed.json').read_bytes()).hexdigest()==digests[0]
        assert seed['card']==c and prep['exit']==0
        row.update(status='已备初态',prep_s=prep['wall_s'],prep_MiB=prep['rss_KiB']/1024,
                   E0=seed['initial']['energy_MeV'],gap0=seed['initial']['gaps_MeV'][0])
        calib=get(d/'boost.json')
        if calib:
            np.testing.assert_allclose(row['E0']-calib['stationary']['energy_MeV'],calib['delta_E'],atol=1.e-9,rtol=0)
            row['boost']=calib['delta_E']
        gpu=get(d/'gpu.json')
        if not gpu:continue
        if gpu['exit'] is None:
            row.update(status='演化中')
            continue
        if gpu['exit']!=0:
            row.update(status='未通过')
            continue
        m,x=read(d)
        assert (gpu['samples']>0 and gpu['gpu_MiB']>0 and m['seed_sha256']==digests[1]
                and m['card']==c and m['folded'] and m['method']=='rk4' and m['device']=='cuda'
                and m['start']==0 and m['dt']==.2 and m['steps']==1200 and m['stride']==5)
        np.testing.assert_allclose(x[:,0],np.arange(241),atol=1.e-12,rtol=0)
        np.testing.assert_allclose(x[0,3],row['E0'],atol=1.e-9,rtol=0)
        project,weights=common_grid(n)
        snaps=[]
        for t in range(0,241,20):
            with np.load(d/('density%d.npz'%(t*5))) as f:
                j=np.argmin(f['r']+abs(f['z']))
                assert np.isfinite(f['rho']).all()
                np.testing.assert_allclose(f['rho'][:,j].sum(),x[t,11],atol=1.e-10,rtol=0)
                snaps.append(project(f))
        snaps=np.asarray(snaps)
        np.testing.assert_allclose((snaps[:,1:]*weights).sum(axis=(1,2)),2*a,rtol=0,atol=1.e-7)
        row.update(status='已完成',wall_s=gpu['wall_s'],evolve_s=m['seconds'],rss_MiB=gpu['rss_MiB'],
                   gpu_MiB=gpu['gpu_MiB'],samples=gpu['samples'],E_drift=m['drift'][2],
                   NZ_drift=max(m['drift'][:2]),projector=m['projector'],edge_max=x[:,13].max(),
                   first008=next((t for t,y in x[:,[0,11]] if y>=.08),None),
                   sep_min=x[:,10].min(),sep_min_t=x[x[:,10].argmin(),0],sep_end=x[-1,10],
                   rho_max=x[:,11].max(),rho_end=x[-1,11],Q20_end=x[-1,14])
        series[a,n]=x
        prev=series.get((a,n-2))
        if prev is not None:
            changes=np.abs(x-prev)
            diff=np.abs(snaps-previous[a])
            row['axis_diff']=diff[:,0,0].max()
            row['density_L1_pct']=100*(diff[:,1:]*weights).sum(axis=(1,2)).max()/(2*a)
            for col,k in [(10,'sep'),(11,'rho'),(14,'Q20'),(15,'gap')]:
                row[k+'_max_diff']=changes[:,col].max()
                row[k+'_rms_diff']=np.sqrt(np.mean(changes[:,col]**2))
        previous[a]=snaps
        if n==6:
            f=ROOT/'validation/impact'/('run%d'%a)/'trace.dat'
            cpu=np.loadtxt(f)
            np.testing.assert_allclose(x,cpu,rtol=1.e-9,atol=1.e-8)
            row['cpu_energy_diff']=abs(x[:,3]-cpu[:,3]).max()
    return rows,series

def write_table(base,rows,series):
    with (base/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows.values() for k in row)))
        writer.writeheader()
        writer.writerows(rows.values())
    lines=['# 氧核正碰的空间网格收敛测试','',
           '[输入卡与复算](../../LISE-TESTS/impact/space/README.md) · [全量指标 CSV](metrics.csv) · [前期时间步验证](../impact/README.md)','',
           '已通过完整轨迹检查 **%d / 8**。演化盒直径 15 fm、轴向长度 30 fm。初始核间距约 15 fm。单核卡片的 nz 为演化盒的一半。网格按 nr dr nz dz 排列，格距单位为 fm。'%len(series),'',
           '## 资源记录','',
           '| 核 | nr | dr | nz | dz | 状态 | 初态秒 | 初态 RSS | 演化秒 | 进程总秒 | 演化 RSS | 显存 |',
           '|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    def val(r,k,fmt='.1f'):
        return format(r[k],fmt) if r.get(k) is not None else '—'
    def add(*args):lines.append('| '+' | '.join(map(str,args))+' |')
    for (a,n),r in rows.items():
        add('O%d'%a,n,r['dr'],4*n,r['dz'],r['status'],*[val(r,k) for k in ('prep_s','prep_MiB','evolve_s','wall_s','rss_MiB','gpu_MiB')])
    lines+=['','内存及显存单位均为 MiB。初态在 CPU host 上用单线程 CPU 制备，各组并行，GNU time 记录耗时和峰值 RSS。演化在 GPU host 的 RTX PRO 4000 Blackwell 上串行运行，FP64、RK4、反射分块、批量 cuBLAS 与 CUDA 图。演化秒含诊断及写盘，进程总秒另含 Python 导入、初始化和末态检查，计时轮询分辨率约 0.2 s。进程 RSS 取 VmHWM 与程序内高水位的较大值。显存为 NVML 每 0.2 秒按任务 PID 查询的最大值，含 CUDA 上下文，可能漏掉短峰。未计入传输和独立注入能量复核。','',
    '## 初态及轨迹','',
    '| 核 | nr | 初始总能量 (MeV) | 推进注入 (MeV) | 初始中子隙 (MeV) | 首达 0.08 (fm/c) | 最小距离 (fm) | 末帧距离 (fm) | 峰值密度 (fm⁻³) | 末帧密度 (fm⁻³) | 最大能量漂移 (MeV) |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for (a,n),r in rows.items():
        name='O%d'%a
        if (a,n) in series:name='[%s](%s/trace.dat)'%(name,r['case'])
        add(name,n,*[val(r,k,'.5f') for k in ('E0','boost','gap0')],val(r,'first008','.0f'),
            *[val(r,k,'.5f') for k in ('sep_min','sep_end','rho_max','rho_end')],val(r,'E_drift','.2e'))
    lines+=['','波数固定为 ±0.22 fm⁻¹，配对相位差为零。注入量按相同网格去掉推进后重算的能量差确定。改变格距时，谱截断 π/dr、π/dz 和 legacy 配对耦合也随之变化。观察到的差异包含初态及实际注入量变化。','',
    '## 相邻网格的全程最大绝对差','',
    '| 核 | nr 变化 | 半盒质心距 (fm) | 中心密度 (fm⁻³) | Q20 (fm²) | 中子隙 (MeV) |',
    '|---|---|---:|---:|---:|---:|']
    for a in (16,20):
        for n in (8,10,12):
            r=rows[a,n]
            add('O%d'%a,f'{n-2} → {n}',*[val(r,k+'_max_diff','.6g') for k in ('sep','rho','Q20','gap')])
    lines+=['','固定 Δt=0.2 fm/c，1200 步。每 1 fm/c 在相同时间点比较，共 241 帧。CSV 另列均方根差。每 20 fm/c 复核一次密度快照。距离按左右半盒积分，重叠后不能直接当作碎片间距。密度取 z=0、最靠轴的 Gauss 点，各网格对应的 r 略有不同。0.08 fm⁻³ 只用作比较阈值。','']
    lines+=['## 相同空间位置的密度对照','',
    '| 核 | nr 变化 | 轴心最大差 (fm⁻³) | 全盒密度相对 L¹ 差的最大值 (%) |',
    '|---|---|---:|---:|']
    for a in (16,20):
        for n in (8,10,12):
            r=rows[a,n]
            add('O%d'%a,f'{n-2} → {n}',val(r,'axis_diff','.6g'),val(r,'density_L1_pct','.6g'))
    lines+=['','13 张快照分别用径向 Legendre 插值及轴向偶余弦展开重建，在 r=z=0 和同一组 84 个径向 Gauss 点、193 个轴向中点上比较。全盒差按 ∫|ρ₂−ρ₁| d³x / (2A) 换算百分比，A 为单核质量数。每帧重建积分的总粒子数误差须小于 10⁻⁷。最大差限定在快照时刻。','']
    if series:
        lines+=['![两组正碰轨迹](traces.png)','']
    if len(series)<8:lines+=['待相邻两档均完整通过后再计算差值。空白项不代表零。','']
    else:
        fine=[rows[a,12] for a in (16,20)]
        factor=np.mean([rows[a,12]['wall_s']/rows[a,10]['wall_s'] for a in (16,20)])
        mem=np.mean([rows[a,12]['gpu_MiB']/rows[a,10]['gpu_MiB'] for a in (16,20)])
        lines[6:6]=['## 判读','',
            '从 0.75 加密至 0.625 fm，两个体系的半盒质心距全程最大差中较大者约为 %.3g fm，全盒密度的快照最大相对差约为 %.3g%%。进程时间和显存分别增至 %.2f 和 %.2f 倍。'%(
                max(r['sep_max_diff'] for r in fine),max(r['density_L1_pct'] for r in fine),factor,mem),'',
            '若主要关心本算例的质心和密度，可用 **nr 10 dr 0.75 nz 40 dz 0.75** 做批量扫描，保留 **nr 12 dr 0.625 nz 48 dz 0.625** 复核。²⁰O 质心距和 Q20 的相邻差并非逐档单调，不从四档拟合收敛阶。两档接近不能证明盒长收敛或连续极限。','',
            '八组最大 N/Z 漂移 %.3g，最大能量漂移 %.3g MeV。²⁰O 加密时能量漂移增加，固定时间步对高能模式的影响需另测。粗网格步长对照不构成细网格的时间收敛证明。[碎片判据及偏心算例](../reactions/README.md)'%(
                max(r['NZ_drift'] for r in rows.values()),max(r['E_drift'] for r in rows.values())),'']
    (base/'README.md').write_text('\n'.join(lines),encoding='utf-8')

def plot(base,series):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(11,8),sharex=True,layout='constrained')
    for j,a in enumerate((16,20)):
        axes[0,j].set_title(f'O-{a} + O-{a}',weight='bold')
        for n,color,ls in zip((6,8,10,12),('#994200','#356db4','#008764','#5c277e'),('-','--','-.',':')):
            if (a,n) not in series:continue
            x=series[a,n]
            for i,col in enumerate((10,11,14)):
                axes[i,j].plot(x[:,0],x[:,col],color=color,ls=ls,label=f'{7.5/n:g} fm',lw=1.65)
        for i,label in enumerate(('Half-box distance (fm)','Central density (fm⁻³)','Mass Q20 (fm²)')):
            ax=axes[i,j]
            if not j:ax.set_ylabel(label)
            ax.set_xlim(0,240)
            ax.grid(alpha=.2)
            ax.set_xticks(np.arange(0,241,40))
        if axes[0,j].lines:axes[0,j].legend(title='dr = dz',ncol=2,frameon=False)
        axes[-1,j].set_xlabel('Time (fm/c)')
    fig.savefig(base/'traces.png',dpi=135)
    plt.close(fig)

if __name__=='__main__':
    base=Path(sys.argv[1])
    rows,series=audit(base)
    if series:plot(base,series)
    write_table(base,rows,series)
    print(len(series),'complete')
