"""Small real, time-even cos(2 phi) Fourier HFB reference, not a 3D Cartesian run."""
import numpy as np
from matched import Lab, weighted
from axial import E2,ETA,W0,bulk
from solver import fill,scf


def kernels(g,count,samples):
    # Fourier transform of the difference kernel. Subtract the zeroth
    # harmonic before quadrature to cancel the coincident ring singularity.
    r,z=g.r,g.z
    a=(r[:,None]-r)**2+(z[:,None]-z)**2
    b=2*r[:,None]*r
    result=np.zeros((count//2+1,len(r),len(r)))
    for angle in np.pi*(np.arange(samples)+.5)/samples:
        weight=(np.cos(angle*np.arange(len(result)))-1)*E2/samples
        result+=weight[:,None,None]/np.sqrt(a+b*(1-np.cos(angle)))
    return result+g.coul


def run(g,c):
    seed,mu,_=scf(g)
    lab=Lab(g)
    count=lab.count
    kernel=kernels(g,count,c['angular_samples'])
    phi=np.arange(count)*2*np.pi/count
    op=(np.cos(2*phi[:,None])*g.r**2).ravel()
    start=np.stack([lab.lift(sp) for sp in seed])
    target=g.numbers
    def solve(lam):
        state=start.copy()
        chem=mu.copy()
        history=[]
        for it in range(1,101):
            data=[lab.densities(x) for x in state]
            rho,gr,nu,j,_,kin=[np.array(y) for y in zip(*data)]
            p=rho[1]
            coeff=np.fft.rfft(p.reshape(count,-1),axis=0)*g.w
            vc=np.fft.irfft(np.einsum('kij,kj->ki',kernel,coeff),n=count,axis=0).ravel()
            vx=-E2*np.cbrt(3*p/np.pi)
            vol,n,u=bulk(*rho)
            so=W0*gr.sum(axis=0)
            fields=([n+lam*op,u+vc+vx+lam*op],2*ETA*gr+W0*j.sum(axis=0),so,g.g*nu)
            new=[]
            for i,h in enumerate(lab.matrices(fields,[0.,0.])):
                chem[i],x=fill([h],target[i]*2,chem[i])
                new.append(x[0])
            err=np.array(new)-state
            residual=abs(err).max()
            if residual<1e-8:break
            history=(history+[(state+.3*err,err.ravel())])[-8:]
            a=np.stack([r for _,r in history])
            mat=a@a.T
            mat+=np.eye(len(mat))*np.trace(mat)*1e-13
            w=np.linalg.solve(mat,np.ones(len(mat)))
            state=sum(x*y for (x,_),y in zip(history,w/w.sum()))
        else:raise ArithmeticError('angular SCF failed')
        energy=kin.sum()+lab.w@(vol+ETA*(gr**2).sum(axis=(0,1))+
                    (so*j.sum(axis=0)).sum(axis=0)+p*(.5*vc+.75*vx)-g.g*(nu**2).sum(axis=0))
        num=rho@lab.w
        np.testing.assert_allclose(num,target,atol=1e-6,rtol=0)
        density=rho.sum(axis=0).reshape(count,-1)
        amplitudes=np.max(abs(np.fft.rfft(density,axis=0)/count),axis=1)
        return dict(E=energy,Qxy=(rho.sum(axis=0)*op)@lab.w,NZ=num.tolist(),iterations=it,
                    residual=residual,harmonics=amplitudes.tolist())
    zero=solve(0.)
    np.testing.assert_allclose(zero['E'],sum(g.functional(*g.densities(seed))[1].values()),atol=1e-6,rtol=0)
    plus=solve(c['lambda_xy'])
    minus=solve(-c['lambda_xy'])
    np.testing.assert_allclose(plus['Qxy'],-minus['Qxy'],atol=1e-5)
    np.testing.assert_allclose(plus['E'],minus['E'],atol=1e-6)
    if abs(zero['Qxy'])>1e-6 or abs(plus['Qxy'])<1e-5:raise ArithmeticError('K2 response')
    return dict(zero=zero,plus=plus,minus=minus,nphi=count,max_m=int(max(lab.l)))
