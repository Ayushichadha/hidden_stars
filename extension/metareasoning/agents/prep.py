import gzip,json
from pathlib import Path
for k in ['cap5','cycle7']:
 x=json.loads(gzip.decompress((Path('../../benchmarks/feedback_math')/(k+'.json.gz')).read_bytes()))
 tab=[[[a[1] for a in r['prefix']],[len(v) for v in r['solutions']]] for r in x]
 Path(k+'.json.gz').write_bytes(gzip.compress(json.dumps(tab).encode(),mtime=0))
