"""Join the original local diagnostic to the exhaustive clocks at the first decision."""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score

root = Path(__file__).resolve().parents[1]
d = pd.read_csv(root/'analysis/counterfactual_persistence_v2_diagnostic/decision_states.csv')
r = pd.read_csv(root/'papers/beyond-the-clock/results/decision_level_metrics.csv')
y = pd.read_csv(root/'experiments/schedule_sweep_k2/per_episode_matrix.csv')
z = d.query('pass_position==2').merge(r.query('eligible_pass==2'),validate='1:1',on='episode_id')
assert len(z)==64 and np.allclose(z.progress,z.c,atol=1e-6)
a = z.merge(y.pivot(index='episode_id',columns='schedule_k',values='tokens_correct'),on='episode_id')
for part in (a,a[a.advantage>0],a[a.advantage<=0]):
    diff = part[2]-part[5]
    print('n, wins, ties, losses, net:',len(part),(diff>0).sum(),(diff==0).sum(),(diff<0).sum(),diff.sum())
t = d.query("split=='held_out' and pass_position==2")
print('global critic pass 2', roc_auc_score(t.advantage>0,t.critic_prediction))
print('full ties', (y.groupby('episode_id').tokens_correct.nunique()==1).sum())
all_states = d.merge(r,left_on=['episode_id','pass_position'],right_on=['episode_id','eligible_pass'],validate='1:1')
assert len(all_states)==384 and np.allclose(all_states.progress,all_states.c,atol=1e-6)
subset=a[(a.split=='held_out') & (a.advantage>0)]
diff=subset[2]-subset[5]
print('critic holdout positives, wins, ties, losses, net:',len(subset),(diff>0).sum(),(diff==0).sum(),(diff<0).sum(),diff.sum())
assert (len(subset),(diff>0).sum(),(diff==0).sum(),(diff<0).sum(),diff.sum())==(7,0,4,3,-8)
