"""Map each numbered page to its actual source. Never execute notebook contents here."""
from pathlib import Path
import re,hashlib,json,sys

BASE='https://github.com/google-deepmind/alphaevolve_repository_of_problems'
COMMIT='8f447457957deac61e28bf1676746f0753b3b2f8'
EXTERNAL='2cce2543e48c89aa3e91614272a698a0147dd2548ea11cf92f1292b7435d38ff'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def parse(root,i):
    page=root/f'problems/{i}.html'
    h=page.read_text().split('const problemData = {')[-1]
    title=re.search(r'title:\s*"(.*?)",',h).group(1)
    link=re.search(r'colabURL:\s*"(.*?)"',h).group(1)
    statement=re.split(r'statement:\s*\x60',h)[1].split('\x60,')[0]
    return title,link,' '.join(statement.split()),sha(page)

def build(root,external):
    status=json.loads((root/'status.json').read_text())
    assert sha(external)==EXTERNAL
    rows=[]
    for i in range(1,68):
        title,link,statement,pagehash=parse(root,i)
        other='alphaevolve_results' in link
        path=external if other else root/link.split('/main/')[-1]
        nb=json.loads(path.read_text())
        code=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
        functions=sorted(set(re.findall(r'^def (\w*(?:score|verif|evaluat|check|calculat)\w*)\(', '\n'.join(code),re.M)))
        rows.append(dict(id=i,title=title.split('. ',1)[1],statement=statement,page_hash=pagehash,
            url=f'{BASE}/blob/{COMMIT}/problems/{i}.html',notebook=link,notebook_hash=sha(path),
            source='external' if other else 'local',code_cells=len(code),scoring_name_hints=functions,
            upstream_status=next((k for k,a in status.items() if i in a),'unlisted')))
    assert parse(root,68)[2]==parse(root,67)[2]
    return rows

if __name__=='__main__':
    rows=build(*map(Path,sys.argv[1:]))
    Path('inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    print(len(rows),len(set(r['notebook_hash'] for r in rows)))
