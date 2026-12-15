"""Compare new observations with making all decisions from pass 2."""
from replay import read_data, intervals, fit, select, partitions, HERE
import pandas as pd
import numpy as np
import json

def main():
    ids, x, y, v = read_data()
    fixed = np.repeat(x[:, :1], 6, axis=1)
    rows = pd.read_csv(HERE/'choices.csv')
    assert list(rows.episode_id) == [f'all:{i:08d}' for i in ids]
    out = {}
    for kind in ('score','state','trees'):
        offline = np.full(len(ids), -1)
        for tr,te in partitions(ids):
            offline[te] = select(fixed[te],fit(fixed[tr],y[tr],kind),kind)
        assert (offline>=0).all()
        online = rows[kind].values-2
        i = np.arange(len(y))
        a = y[i,offline]-y[i,rows.clock.values-2]
        b = y[i,online]-y[i,offline]
        out[kind] = dict(early_pp=100*a.sum()/v.sum(),feedback_pp=100*b.sum()/v.sum(),
                         changes=int((offline!=online).sum()),
                         intervals=intervals(ids,np.column_stack([a,b,v]),110).tolist())
        rows[kind+'_initial'] = offline+2
    rows.to_csv(HERE/'feedback.csv',index=False)
    (HERE/'feedback.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
