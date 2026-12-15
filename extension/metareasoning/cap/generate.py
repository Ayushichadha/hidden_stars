import gzip,json
from run_math import tables,simulate,verify

FIRST=82000000
N=8192

if __name__=='__main__':
    tab=tables('cap5')
    rows=[]
    for i in range(FIRST,FIRST+N):
        row=simulate('cap5',tab,i)
        for s in row['solutions']:
            verify('cap5',s)
        rows.append(row)
        if len(rows)%1024==0:
            print(len(rows),flush=True)
    with open('test.json.gz','xb') as f:
        f.write(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
