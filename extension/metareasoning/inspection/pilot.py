from worker import *
import solver as s
w=training(99011)
c,y=sample(w,99012,131072)
results=[]
for bins in [[.35,.72],[.4,.8],[.4,.75,.95],[.5,.8,.92],[.35,.65,.90],[.3,.6,.85],[.6,.85],[.55,.86,.97]]:
 x=np.digitize(c,bins)
 for step in [.04,.055,.07,.085,.10,.115]:
    for cost in [.01,.015,.02,.025,.03]:
        a=s.aggregate(x,y,len(bins)+1,step,cost)
        fit=[s.fit(*a,m) for m in ('calendar','adaptive')]
        delta=(fit[-1][0]-fit[0][0])/len(y)
        results.append((round(delta,7),bins,step,cost,fit[-1][1]))
for r in sorted(results,reverse=True)[:8]:print(r[:4])
print(max(results))
