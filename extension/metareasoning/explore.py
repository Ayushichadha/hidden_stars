"""Build the complete interactive exhibit from local analysis files, using Python 3.12."""
from pathlib import Path
from fractions import Fraction
import csv
import json

root = Path(__file__).resolve().parent

def read(name):
    return json.loads((root / name).read_text())

def records(name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))

def bundle():
    frontier = read('theory/frontier.json')
    for f in frontier.values():
        for s in f['segments']:
            s['c'] = float(Fraction(s['from_price']))
    fitted = {'cap': [[r['cost'],r['mean'],r['queries'],r['net']]
                      for r in read('cap/results.json')['curve']],
              'baby': [[r['cost'],*r['table']['selective']] for r in read('baby/new.json')]}
    pilots = {a+b:read('agents/'+a+b+'.json') for a in 'ABCDEF' for b in '12'}
    trials = {a+b:read('spencer/'+a+b+'.json') for a in 'SB' for b in '12'}
    return dict(confirmation=read("confirmation/results.json"), frontier=frontier, fitted=fitted, pilots=pilots, trials=trials,
                scores=records('agents/results.csv'), memory=read('agents/panel.json'),
                matrix=records('spencer/results.csv'))

PAGE=r'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>The value of another observation · Hidden Stars</title>
<style>
:root{--navy:#152d3b;--green:#00665d;--blue:#405ba1;--hint:#526573;--border:#d5ddd9;--bg:#f8f8f4;--tint:#e5f2ee}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--navy);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1120px;padding:25px 4% 44px}header,footer,.line{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{border-top:4px solid var(--navy);padding:12px 0 2px}footer{margin-top:34px;border-top:1px solid var(--border);padding-top:15px}
small,header,.tag{font-weight:700;text-transform:uppercase;font-size:12px;letter-spacing:.1em;color:var(--green)}h1,h2,h3{font:normal 34px/1.1 Georgia,serif;margin:20px 0 10px}h1{font-size:clamp(36px,5.2vw,61px);letter-spacing:-.035em}h3{font-size:25px}
p{margin:8px 0 15px;max-width:870px}.muted,footer{color:var(--hint);font-size:14px}strong,b{font-weight:650}
nav,.choices{display:flex;gap:7px;flex-wrap:wrap;align-items:center}nav{margin:24px 0 25px;border-bottom:1px solid var(--border)}
button,select{font:inherit;font-weight:550;font-size:14px;color:var(--navy);background:#fff;cursor:pointer;border:1px solid #b6c6c3;padding:8px 13px;border-radius:5px;max-width:100%}
button:hover,select:hover{border-color:var(--green);color:var(--green)}button[aria-pressed=true]{background:var(--navy);border-color:var(--navy);color:white}
nav button{border:0;border-radius:5px 5px 0 0;background:transparent;padding:11px 14px}nav button[aria-pressed=true]{background:var(--navy)}
:focus-visible{outline:3px solid #c98139;outline-offset:3px}
.panel{margin:18px 0;background:white;border:1px solid var(--border);border-radius:7px;padding:18px}
.chart{display:grid;grid-template-columns:minmax(0,1.8fr) minmax(224px,1fr);gap:24px;align-items:center}
.chart>div{min-width:0}svg{width:100%;display:block}svg text{font:14px system-ui;fill:var(--hint)}
input{width:100%;margin:16px 0 4px;accent-color:var(--green)}output{font:32px Georgia,serif;color:var(--green)}
#presets button{padding:4px 9px;font-size:13px}.key{font-size:14px;font-weight:600}.key i{display:inline-block;width:24px;border-bottom:3px solid var(--green);vertical-align:middle;margin-right:6px}
.key i.dash{border-bottom:3px dashed var(--blue);margin-left:15px}
.note{background:var(--tint);padding:14px 18px;border-left:3px solid var(--green);margin:18px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;text-align:right;width:100%;font-size:14px;white-space:nowrap;background:white}th,td{padding:9px;border-bottom:1px solid var(--border)}th{font-weight:580;background:#edf1ee}th:first-child,td:first-child{text-align:left}
tr.focus td{background:var(--tint);font-weight:650;color:var(--green)}code{font-size:15px;color:var(--green);font-weight:650}
details{margin:16px 0}summary{cursor:pointer;color:var(--green);font-weight:650}article{border-top:1px solid var(--border);padding:15px 0 5px}article p{font:19px/1.45 Georgia,serif}
dl{display:grid;grid-template-columns:auto 1fr;gap:8px 14px;font-size:14px}dt{font-weight:700}dd{margin:0}
@media(max-width:740px){.chart{grid-template-columns:1fr;gap:18px}.panel{padding:12px}nav{gap:4px}nav button{border-radius:4px;padding:8px;font-size:13px}header{font-size:11px}h2{font-size:29px}svg text{font-size:16px}select{width:100%}table{font-size:13px}th,td{padding:7px}}
</style></head>
<body><main>
<header><span>Hidden Stars &nbsp; / &nbsp; Research notebook</span><span>15 Dec 2026</span></header>
<h1>What is another observation worth?</h1>
<p>A supervisor can commit to a strategy now, wait without checking, or request another score. Explore the tradeoff and inspect the choices made by 16 Codex sessions in two ASTRA pilots.</p>
<nav aria-label="Research exhibits"><button>01 &nbsp; Observation price</button><button>02 &nbsp; Live decisions</button><button>03 &nbsp; Schedule design</button></nav>
<section>
<div class="line"><div class="choices" id="workers"><button>Cap sets</button><button>BabyAI</button></div><span class="muted" id="samples"></span></div>
<div class="panel">
<div class="chart"><div><div class="key"><i></i>Training <i class="dash"></i>Evaluation</div>
<svg id="curve" viewBox="0 0 560 289" role="img" aria-label="Best net gain over initial assignment at each price, with both curves optimized separately on the corresponding sample"></svg>
<div class="muted" id="axis"></div></div>
<div><label for="price" class="tag">Price per reading</label><br><output for="price" id="display"></output>
<div class="muted" id="unit"></div>
<input type="range" id="price" min="0" max="1000" step="1">
<div class="line muted"><span>0</span><span id="limit"></span></div>
<p id="signal" class="muted"></p>
<b>Jump to a tested price</b><div class="choices" id="presets" style="margin-top:8px"></div></div></div></div>
<h2>How much could the signal buy?</h2>
<p>Each curve comes from optimizing on the completed sample. Net gain subtracts the best assignment based on the free initial observation and the price of all later readings. The last column shows the price where the best advantage drops to zero.</p>
<div id="optima" aria-live="polite"></div>
<div class="note" id="actual"></div>
<div id="follow"><h3>Independent test on 32,768 additional cap-set starts</h3>
<p>The supervisor sees one bit. A stronger competitor can choose any switch time for each exact starting size. The other competitor checks the threshold repeatedly. Both gains are net vertices per start. Parentheses give simultaneous one-sided 95% lower limits.</p>
<div id="follow-table"></div><p class="muted">These two prices were chosen using the earlier sample. Each row scores its own frozen policy on new starts. A positive lower limit supports a gain for that comparison.</p></div>
<details><summary>See the complete empirical price curves</summary><p class="muted">Each row lists a new optimal policy from the indicated price up to the next breakpoint. Ties go to fewer readings. Fractions are exact.</p><div id="segments"></div></details>
<p class="muted">The supervisor pays a hypothetical cost in reward units. The worker keeps its normal observations and candidate or action budget. Fewer readings do not establish a runtime saving. Evaluation optima are retrospective diagnostics. A deployable policy may perform worse.</p>
</section>
<section hidden>
<div class="line"><small>ASTRA &nbsp; / &nbsp; Pilot 1</small><select id="agent" aria-label="Live decision session"></select></div>
<h2>When did the agent ask for another score?</h2>
<p>Each session controlled two construction searches in groups. Every start got five windows of four proposals each. The worker made fresh greedy constructions until switching permanently to repairing the incumbent. Later readings cost 0.01 vertices each.</p>
<div class="note"><b>Compare B1, C1 and D1 on cap sets.</b> C1 and D1 each bought 851 readings and then made exactly the same choices as B1, which committed immediately. All three obtained the same gross score.</div>
<div id="live"></div>
<details><summary>How to read the decision log</summary>
<dl><dt>Tasks</dt><dd>Cap sets in five dimensions over the field of order three and independent sets in the strong cube of the seven-cycle. Both maximize set size.</dd>
<dt>Bins</dt><dd>L, E and H mean below, equal to or above 37 vertices for cap sets and 28 for the cycle. X hides the starting score. A dash indicates a skipped observation.</dd>
<dt>K0 … K5</dt><dd>Commit to the indicated total number of broad windows. K0 repairs immediately. K5 stays broad.</dd>
<dt>Q1 … Q4</dt><dd>Continue broad search and read the score again at the indicated boundary.</dd>
<dt>DP</dt><dd>Dynamic programming advice uses observations and utilities from 4,096 development starts per task. Both F sessions followed all advice.</dd></dl><div id="memory"></div></details>
<h3>Recorded decisions</h3><p class="muted">Each quoted explanation covers the entire batch at that time. K commits, Q requests another reading. The numbers indicate window boundaries.</p><div id="log"></div>
<details><summary>Compare all sessions and reference policies</summary><div id="all"></div></details>
<p class="muted">The same 1,024 starts per task were reused in all sessions. Each condition has only two conversations. Group decisions, shared histories and variable inference effort limit causal conclusions about memory or model behavior.</p>
</section>
<section hidden>
<div class="line"><small>ASTRA &nbsp; / &nbsp; Pilot 2</small><select id="designer" aria-label="Schedule design session"></select></div>
<h2>Can feedback improve an experiment plan?</h2>
<p>Four sessions each proposed eight schedules for order-ten Spencer discrepancy. Every trial used the same 128 development starts. Sequential sessions saw results after each trial. Batch sessions submitted all eight schedules at once.</p>
<div class="note"><b>All four sessions tried eight voting moves first.</b> The best development schedule from each session was evaluated on 1,024 fresh starts. All four had lower test means than the original eight votes.</div>
<div id="selected"></div>
<details open><summary>Five available moves</summary><p class="muted">R restarts the sign matrix. L flips a random entry. D flips one entry in each of two rows. T targets a single minimizing sign vector. W lets all minimizing sign vectors vote on the entry to flip. Keep improvements and favor fewer minimizers on ties. Each schedule evaluates eight proposals after initialization. Voting uses extra internal work.</p></details>
<h3>Development notebook</h3><p class="muted">Score is discrepancy divided by √10. Higher is better. The selected schedule maximizes mean score, breaking ties by fewer minimizing vectors up to sign and then earlier proposal.</p><div id="trials"></div>
<h3>Matched test outcomes</h3><p class="muted">The count records unnormalized discrepancy of at least four. The final column compares with eight votes, with a descriptive paired 95% interval across starts.</p><div id="matrix"></div>
<p class="muted">There are two sessions per condition. The experimenter supplied the moves. These observations describe selected schedules and offer no estimate of model-level uncertainty.</p>
</section>
<footer><span>A Score Is Not a Policy &nbsp; · &nbsp; Metareasoning experiments</span><span>Offline exhibit &nbsp; / &nbsp; Local data only</span></footer>
</main><script>
const d=__DATA__;
const $=id=>document.getElementById(id);
const write=(id,s)=>$(id).innerHTML=s;
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const num=(x,n=5)=>(+x).toFixed(n);
const fmt=x=>(+x).toLocaleString('en-US');
const table=(fields,rows,active=()=>false)=>'<div class="scroll"><table><thead><tr>'+fields.map(f=>'<th>'+f+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(active(r,i)?'focus':'')+'">'+r.map(s=>'<td>'+s+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
function toggle(sel,fn){const bs=[...document.querySelectorAll(sel+' button')];bs.forEach((b,i)=>b.onclick=()=>{bs.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));fn(i)});bs[0].click()}
toggle('nav',i=>document.querySelectorAll('section').forEach((e,j)=>e.hidden=i!==j));
let mode,baby,max,train,test;
const reward=x=>baby?num(x*100,4)+'%':num(x);
const gain=x=>baby?num(x*100,4)+' pp':num(x);
function draw(c){
 $('follow').hidden=baby;
 const followup=['0.01','0.03'].map(key=>{const v=d.confirmation[key];return [key,num(v.queries,3),num(v.net),...v.gains.map((g,j)=>num(g)+' ('+num(v.lower[j])+')')]});
 write('follow-table',table(['Price','Reads','Net mean','Gain over exact size','Gain over repeated checks'],followup,r=>Math.abs(+r[0]-c)<1e-12));
 const chart=$('curve'),x=a=>68+470*a/max;
 const peak=baby?.004:.06,y=a=>237-200*a/peak;
 const at=f=>f.segments.filter(s=>s.c<=c+1e-12).at(-1);
 const diff=f=>Math.max(0,at(f).mean_reward-c*at(f).mean_reads-f.segments.at(-1).mean_reward);
 let svg='';
 for(let i=0;i<=4;i++){
   let yy=y(i*peak/4),xx=x(i*max/4);
   svg+='<path d="M68 '+yy+' H538" stroke="#d5ddd9"/><text x="57" y="'+(yy+5)+'" text-anchor="end">'+num(i*peak/4*(baby?100:1),baby?1:3)+'</text><text x="'+xx+'" y="267" text-anchor="middle">'+num(i*max/4,4)+'</text>';
 }
 for(const [j,f] of [train,test].entries()){
   let points=f.segments.map(s=>[x(s.c),y(s.mean_reward-s.c*s.mean_reads-f.segments.at(-1).mean_reward)]);
   points.push([x(max),y(0)]);
   svg+='<polyline fill="none" stroke-width="3" stroke="'+(j?'#405ba1':'#00665d')+'" stroke-dasharray="'+(j?'7 4':'none')+'" points="'+points.map(p=>p.join(',')).join(' ')+'"/>';
 }
 svg+='<path d="M'+x(c)+' 25 V237" stroke="#526573" stroke-dasharray="3 3"/>';
 for(const [j,f] of [train,test].entries())svg+='<circle cx="'+x(c)+'" cy="'+y(diff(f))+'" r="'+(j?4:7)+'" fill="'+(j?'#405ba1':'#00665d')+'" stroke="white"/>';
 chart.innerHTML=svg;
 write('display',num(c));$('price').value=Math.round(1000*c/max);
 for(let b of $('presets').children)b.setAttribute('aria-pressed',String(Math.abs(+b.textContent-c)<1e-12));
 write('optima',table(['Sample','Gross mean','Reads / start','Net mean','Net gain','Break-even'],[train,test].map((f,j)=>[j?'Evaluation':'Training',reward(at(f).mean_reward),num(at(f).mean_reads,4),reward(at(f).mean_reward-c*at(f).mean_reads),gain(diff(f)),num(f.segments.at(-1).c,6)])));
 let r=d.fitted[mode].find(v=>Math.abs(v[0]-c)<1e-12);
 write('actual','<b>Policy fitted on training data.</b> '+(r?'On the evaluation sample it used '+num(r[2],4)+' later readings per start. Its gross mean was '+reward(r[1])+' and its net mean was '+reward(r[3])+'.':'No fitted policy was tested at this price. Choose one of the tested prices above to see an independent evaluation.'));
}
$('price').oninput=()=>draw(max*$('price').value/1000);
toggle('#workers',i=>{
 baby=i===1;mode=baby?'baby':'cap';max=baby?.05:.1;
 train=d.frontier[mode+'_train'];test=d.frontier[mode+'_heldout'];
 write('samples',fmt(train.n)+' training &nbsp; / &nbsp; '+fmt(test.n)+' evaluation starts');
 write('axis','Horizontal axis · price per reading<br>Vertical axis · net gain in '+(baby?'percentage points (pp)':'vertices per start'));
 write('limit',max);write('unit',baby?'Probability of success':'Vertices');
 write('signal',baby?'A reading reveals two bits about door access and map growth. Success requires reaching the requested object within 40 actions.':'A reading tells the supervisor if the current set contains at least 37 vertices. A switch replaces random restarts with local repair.');
 write('presets',d.fitted[mode].map(r=>'<button>'+r[0]+'</button>').join(''));
 for(let b of $('presets').children)b.onclick=()=>draw(+b.textContent);
 write('segments',table(['Sample','From price','Total readings',baby?'Missions solved':'Total vertices'],[train,test].flatMap((f,j)=>f.segments.map(s=>[j?'Evaluation':'Training',s.from_price,fmt(s.total_reads),fmt(s.total_reward)]))));
 draw(baby?.005:.01);
});
const task=k=>k==='cap5'?'Cap sets':'Cycle';
const treatments={A:'Task only',B:'Initial bin',C:'Latest bin',D:'Queried history',E:'History + failure panel',F:'History + failure panel + DP'};
function pick(id,names,fn,initial){
 write(id,Object.entries(names).map(([k,v])=>'<option value="'+k+'">'+k+' · '+v+'</option>').join(''));
 $(id).onchange=()=>fn($(id).value);$(id).value=initial;fn(initial)
}
function liveTable(rows,id){
 return table(['Task','Session','Gross','Reads / start','Net','Net − initial¹'],rows.map(r=>[task(r.task),r.session,num(r.gross),num(r.reads,4),num(r.net),num(r.vs_initial)]),r=>r[1]===id);
}
pick('agent',Object.fromEntries(Object.keys(d.pilots).map(a=>[a,treatments[a[0]]])),id=>{
 write('live',liveTable(d.scores.filter(r=>r.session===id),id)+'<p class="muted">¹ Relative to the training-selected assignment for each initial bin. All units except reads are mean vertices per start.</p>');
 write('all',liveTable(d.scores,id));
 write('memory','<p>Sessions E and F saw the following development panel comparing immediate repair with staying broad.</p>'+table(['Task','Bin','Starts','Immediate lost','Broad lost'],d.memory.map(([k,...rest])=>[task(k),...rest])));
 write('log',d.pilots[id].map(r=>'<article><small>Boundary '+r.cards[0][1]+'</small><p>“'+esc(r.reason)+'”</p>'+table(['Task','Bins','Starts','Action',...(id[0]==='F'?['DP advice']:[])],r.cards.map(([k,t,h,n,a],j)=>[task(k),'<code>'+esc(h)+'</code>',fmt(n),'<code>'+r.actions[j]+'</code>',...(a?[a]:[])]))+'</article>').join(''));
},'D1');
pick('designer',Object.fromEntries(Object.keys(d.trials).map(a=>[a,a[0]==='S'?'Sequential':'Batch'])),id=>{
 const selected=d.matrix.find(r=>r.chosen_by.split(' ').includes(id));
 write('selected','<h3>Selected schedule &nbsp; <code>'+selected.plan+'</code></h3>Mean test score '+num(selected.mean)+' &nbsp; · &nbsp; Eight votes '+num(d.matrix.find(r=>r.plan==='WWWWWWWW').mean));
 write('trials',d.trials[id].map((r,i)=>'<article><small>Trial '+(i+1)+' &nbsp; / &nbsp; '+r.plan+(r.plan===selected.plan?' &nbsp; · &nbsp; Selected':'')+'</small><p>“'+esc(r.hypothesis)+'”</p><div class="muted">Score '+num(r.score)+' &nbsp; · &nbsp; '+r.high+' / 128 reached four &nbsp; · &nbsp; '+num(r.minimizers,2)+' mean minimizers</div></article>').join(''));
 write('matrix',table(['Schedule','Session','Mean','≥ 4 / 1,024','Difference [95%]'],d.matrix.sort((a,b)=>b.mean-a.mean).map(r=>[r.plan,r.chosen_by||'Control',num(r.mean),r.four_or_more,num(r.vs_W)+' ['+num(r.lo)+', '+num(r.hi)+']']),r=>r[0]===selected.plan));
},'S2');
</script></body></html>'''

if __name__=='__main__':
    encoded=json.dumps(bundle(),separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
    (root/'explore.html').write_text(PAGE.replace('__DATA__',encoded))
