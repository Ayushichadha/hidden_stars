"""Index-level screening. Source table contents can change over time."""
import csv
import hashlib
from pathlib import Path
import sys
from lxml import html

HERE=Path(__file__).resolve().parent
DIGEST='c0f3b4353f866caa8751aa155d623f22b013e8481274dffd9ce02a5d6522a02b'
GROUPS={
    'new pilot':{
        '98a':'Check a 75 by 75 grid for collinear triples. A single size cannot estimate a liminf.',
        '10c':'Check order-ten sign matrices by enumeration. This is a restricted family of real matrices.'},
    'earlier worker':{
        '4a':'Check finite cap sets by modular sums. Earlier independent study used dimension five.',
        '9a':'Check independent sets by cyclic distances. Earlier study used the third power.'},
    'finite shortlist':{
        '4b':'Count selected integers after excluding square differences.',
        '4c':'Exclude nonconstant three-term progressions in an integer interval.',
        '5a':'Check uniqueness of unordered pair sums on a finite interval.',
        '5b':'Enumerate four-element subsets and largest Sidon subsets in small sets.',
        '6a':'Test small families for pairwise union closure and count element frequencies.',
        '11b':'Enumerate small cube subsets and their boundaries, after confirming the boundary convention.',
        '17a':'Count monochromatic cliques in a fixed two-color edge assignment.',
        '17b':'Check triangle-free graphs and certify independence numbers on small graphs.',
        '23b':'Compare finite sign matrix singular values with high precision near degeneracy.',
        '24a':'Enumerate all signs for a small unit-column matrix.',
        '29a':'Search finite five-dimensional spherical codes with separation checks.',
        '37a':'Enumerate truth tables and calculate degree and sensitivity on small cubes.',
        '44a':'Count relevant variables and degree via Boolean transforms.',
        '49a':'Test all triples in small candidate set families for sunflower intersections.',
        '53a':'Search zero-sum-free sequences on finite groups using subset-sum states.',
        '71a':'Use small truth tables and a Walsh transform for entropy and influence.',
        '75a':'Compare tour enumeration to a subtour LP on small integer metrics.',
        '84a':'Count equal squared distances in integer point sets.',
        '84b':'Enumerate sums and products of finite integer sets.',
        '89a':'Count monochromatic four-cliques on small edge-colored graphs.',
        '89b':'Count monochromatic five-cliques on small edge-colored graphs.',
        '89c':'Count monochromatic six-cliques on small edge-colored graphs.',
        '89d':'Count monochromatic seven-cliques on small edge-colored graphs.',
        '95a':'Enumerate all orientations for small ring loading instances.',
        '96a':'Check directed triangles and minimum out-degree on a finite graph.',
        '99a':'Enumerate strategies on a truncated finite hat sequence.',
        '101a':'Verify the balancing constraint on small colorings after confirming its definition.',
        '103a':'Compute exact areas of all triples on a fixed rational grid.'},
    'requires modeling':{
        **{i:'Choose a function basis and verify the continuous extremum or bound the discretization error.'
           for i in '1a 1b 1c 1d 16a 42a 46a 47a 54a 57a 57b 57c 59a 60a 68a 69a 93a 97a'.split()},
        **{i:'Build a finite approximation and check how coverage or separation extends between sampled constraints.'
           for i in '13a 13b 22a 22b 22c 25a 27a 28a 34a 36a 39a 41a 41b 43a 73a 78a 100a 102a 102b 102c'.split()},
        **{i:'Specify sampling distribution, finite sizes and independent estimation of noise before tuning.'
           for i in '12a 19a 20a 20b 20c 31a 31b 38a 52a 80a 91a 92a'.split()},
        **{i:'Define the finite normalization and bridge from finite scores to the extremal quantity.'
           for i in '3a 3b 3c 3d 3e 10a 10b 11a 18a 23a 23c 26a 26b 27b 30a 32a 35a 35b 40a 40b 50a 55a 90a 94a'.split()},
    }
}
DEFER='No low-cost finite search objective identified in the index review. Check the primary literature before inclusion.'


def triage(k):
    for name,group in GROUPS.items():
        if k in group:
            return name,group[k]
    return 'defer', DEFER


def main(page):
    if hashlib.sha256(page.read_bytes()).hexdigest()!=DIGEST:
        raise ValueError('Source changed. Review new rows before rebuilding.')
    rows=[]
    for row in html.parse(str(page)).xpath('//tr[td]'):
        cells=row.xpath('td')
        display,title,lo,hi=[' '.join(cell.text_content().split()) for cell in cells]
        url=cells[0].xpath('a/@href')[0]
        slug=Path(url).stem
        group,reason=triage(slug)
        rows.append(dict(slug=slug,display=display,description=title,lower_snapshot=lo,
                         upper_snapshot=hi,asterisk='*' in lo+hi,group=group,note=reason,url=url))
    keys={row['slug'] for row in rows}
    assert len(keys)==len(rows)==145
    assert all(k in keys for group in GROUPS.values() for k in group)
    with (HERE/'tao.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
