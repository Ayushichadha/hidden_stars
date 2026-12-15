"""Build an offline viewer from recorded decisions, preserving trial order."""
import csv
import json
from pathlib import Path
import lab

HERE = Path(__file__).resolve().parent
with (HERE/'results.csv').open() as f:
    rows = list(csv.DictReader(f))[:48]
sessions = []
for r in rows:
    log = json.loads((HERE/'sessions'/(r['sid']+'.json')).read_text())
    programs = [z['program'] for z in log['trials']]
    assert programs == r['programs'].split()
    sessions.append(dict(sid=r['sid'], programs=programs, **lab.design()[r['sid']],
                         gains=[z['gain'] for z in log['trials']],
                         cpu=[z['cpu_ns']/1e6 for z in log['trials']],
                         test=json.loads(r['test_by_program']), initial=float(r['initial'])))
(HERE/'explore.html').write_text((HERE/'viewer.template').read_text().replace('DATA_PLACEHOLDER',json.dumps(sessions)))
