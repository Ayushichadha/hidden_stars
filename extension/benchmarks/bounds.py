"""Conditional one-sided bound for a fixed signal alphabet, independent test resets."""
from pathlib import Path
import json
import numpy as np
from prefix import audit,codes


def upper(gap,contested,n,delta=.05):
    # D = optimal prefix success minus mean external comparator success.
    # D in [-1,1], and D^2 <= 1{some actions differ in success}.
    L=np.log(2/delta)
    v=min(1.,contested+np.sqrt(L/(2*n)))
    b=2*L/(3*n)
    radius=b+np.sqrt(b*b+2*v*L/n)
    return dict(observed_gap=gap,contested=contested,v_upper=v,radius=radius,upper=gap+radius)


def compare(source,ref):
    data=np.load('babyai/'+source+'.npz')
    x,y=data['x'],data['y']
    assert y.shape[:2]==x.shape[:2]
    detailed=[]
    for signals,outcomes in zip(x,y):
        z=codes(signals)
        result=audit(z,outcomes)
        result['initial']=audit(np.repeat(z[:,[0]],5,axis=1),outcomes)['prefix']
        result['full']=audit(np.where(signals[:,:,0]<0,-1,
            np.unique(signals.reshape(-1,14),axis=0,return_inverse=True)[1].reshape(z.shape)),outcomes)['prefix']
        assert result['constant']<=result['initial']<=result['prefix']<=result['full']<=result['oracle']
        detailed.append(result)
    n=int(y.size//6)
    rates={k:sum(row[k] for row in detailed)/n for k in ['constant','initial','prefix','full','oracle']}
    return dict(n=n,reference=ref,details=detailed,rates=rates,certificate=upper(
        rates['prefix']-ref,np.mean(np.ptp(y,axis=-1)),n))


def main():
    base=json.loads(Path('babyai/results.json').read_text())['rates']['clock'][-1]
    fresh=json.loads(Path('confirmation.json').read_text())['clock']['rate']
    result=dict(original=compare('test',base),fresh=compare('fresh_test',fresh))
    Path('bounds.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['fresh']['rates'],result['fresh']['certificate'])


if __name__=='__main__':main()
