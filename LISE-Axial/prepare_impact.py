"""Save a common head-on initial state for CPU, GPU and step-size studies."""
from pathlib import Path
import json,sys
import numpy as np
from stages import incoming
from axial import Axial,B
from run import observe,save_state

if __name__=='__main__':
    card,out=map(Path,sys.argv[1:])
    c=json.loads(card.read_text())
    out.mkdir(parents=True)
    if len(c['pair_phase'])!=2 or c['wave_number']<0:raise ValueError('invalid boost')
    small=Axial(c['nr'],c['nz'],c['dr'],(c['N'],c['Z']),dz=c['dz'],regulator=c['regulator'])
    g,states,mu,sv=incoming(small,c)
    obs=observe(g,states)
    np.testing.assert_allclose(obs['NZ'],g.numbers,rtol=0,atol=1e-7)
    save_state(out/'seed.npz',g,states,mu)
    record=dict(card=c,initial=obs,min_overlap=sv,nominal_Ecm=2*sum(small.numbers)*B*c['wave_number']**2)
    (out/'seed.json').write_text(json.dumps(record,indent=2,allow_nan=False))
    print(obs)
