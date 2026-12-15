from pathlib import Path
import gzip,json,sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cap'))
from run_math import simulate,tables,verify
def block(j):
    tab=tables('cap5')
    rows=[]
    for i in range(1024):
        r=simulate('cap5',tab,96200000+1024*j+i)
        for s in r['solutions']:verify('cap5',s)
        rows.append(r)
    with gzip.GzipFile(f'rows{j:02d}.json.gz','xb',compresslevel=3,mtime=0) as f:
        f.write(json.dumps(rows,separators=(',',':')).encode())
    return j
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        for j in pool.map(block,range(32)):print(j,flush=True)
