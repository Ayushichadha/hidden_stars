"""Package a self-contained local results browser. No remote scripts or telemetry."""
from pathlib import Path
import json,csv
def data(name):return json.loads(Path(name+'.json').read_text())
def build():
    records=data('screen')
    routes=data('routing')
    follow=data('followup')
    local=data('local_examples')
    public=data('public_examples')
    new={r['id']:r for r in follow}
    rows=[]
    for item,r in zip(records,routes):
        i=r['id']
        f=new.get(i,{})
        rule=r['rule']
        cut=rule['threshold']
        a,b=('A','B') if rule['low']==0 else ('B','A')
        text=f'Always {a}' if cut is None else f'{a} at or below {cut:.9g}, otherwise {b}'
        check='Replicated' if f.get('pass_both') else ('Inconclusive' if f else 'Screened')
        rows.append({**{k:v for k,v in item.items() if k!='trials'},'initial_rule':text,
            'eval_A_wins':r['a_wins'],'eval_B_wins':r['b_wins'],'eval_ties':80-r['a_wins']-r['b_wins'],
            'selected':'AB'[r['fixed']],'selected_mean':r['fixed_mean'],'router_mean':r['router_mean'],
            'gain':r['gain'],'ci_low':r['ci'][0],'ci_high':r['ci'][1],'changed':r['changed'],
            'status':check,'fresh_gain':f.get('min_gain'),'fresh_lower':min(f['lower']) if f else None,
            'examples':len(local.get(str(i),public.get(str(i),[])))})
    with open('catalogue.csv','w',newline='') as stream:
        w=csv.DictWriter(stream,rows[0].keys())
        w.writeheader();w.writerows(rows)
    log=[json.loads(l) for l in Path('edits.jsonl').read_text().splitlines()]
    table=dict(rows=rows,log=log,packing=data('packing'),loops=data('comparison'))
    raw=json.dumps(table,ensure_ascii=False,separators=(',',':')).replace('</','<\\/')
    Path('explorer.html').write_text(Path('template.html').read_text().replace('/*DATA*/null',raw))
if __name__=='__main__':build()
