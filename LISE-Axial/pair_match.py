'''Experimental matching of the free, static pair susceptibility in two bases.
No fitted HFB observables. The resulting constant is kept fixed throughout TD.
'''
import numpy as np


def match_pair(grid, kinetic, cube_g, energy=5., diffuseness=.52):
    if grid.boundary not in ('wall','periodic') or grid.dr != grid.dz or grid.nz != 2*grid.nr:
        raise ValueError('pair matching requires an equal-spacing D=L cylinder with wall or periodic z')
    n, h = grid.nz, grid.dr
    radius = 1.14*sum(grid.numbers)**(1/3)
    def profile(r):
        return 1/(1+np.exp((r-radius)/diffuseness))
    form = profile(np.hypot(grid.r, grid.z))
    cyl = 0.
    for b in grid.blocks:
        t = b.t+energy
        # Positive Omega counts both spin components and half the orbital partners.
        for sl,phi,*_ in b.comp:
            m = phi.T@((form*grid.w)[:,None]*phi)
            cyl += np.sum(m*m/(t[sl,None]+t[sl]))
    cyl /= grid.w@(form**2)
    # Integrate 1/(Ta+Tb+2E) as a Laplace transform of the two heat kernels.
    x = (np.arange(n)-n//2)*h
    f = profile(np.sqrt(sum(v*v for v in np.ix_(x,x,x))))
    weights = abs(np.fft.fftn(f)/n**3)**2
    k = 2*np.pi*np.fft.fftfreq(n,d=h)
    t = kinetic*sum(v*v for v in np.ix_(k,k,k))+energy
    cube = 0.
    z,w = np.polynomial.legendre.leggauss(80)
    for a,b in zip((z+1)/2,w/2):
        tau = a/((1-a)*2*energy)
        kernel = np.fft.fftn(np.exp(-tau*t))
        cube += b*np.sum(weights*np.fft.ifftn(abs(kernel)**2).real)/((1-a)**2*2*energy)
    cube /= h**3*(f*f).sum()
    result = 1/(1/cube_g+cyl-cube)
    if not np.isfinite(result) or result<=0:
        raise ValueError('invalid matched coupling')
    return float(result)
