from pathlib import Path
import sys,gzip,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cap'))
from run_math import tables,simulate,verify
if __name__=='__main__':
    t=tables('cycle7')
    rows=[]
    for i in range(94600000,94608192):
        row=simulate('cycle7',t,i)
        for v in row['solutions']:verify('cycle7',v)
        rows.append(row)
        if len(rows)%1024==0:print(len(rows),flush=True)
    with open('test.json.gz','xb') as f:
        f.write(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
