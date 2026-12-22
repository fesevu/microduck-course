import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import csv

runs = np.genfromtxt('data/runs.csv', delimiter=',', skip_header=1)
trace = np.loadtxt('data/trace.csv',delimiter=',',skiprows=1)
levels = np.unique(runs[:,0])
def group(data,k,m):
    return data[(data[:,0]==k)&(data[:,1]==m)]

def graph(name, x, y, curves, legend=True):
    fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained')
    for i,(xs,ys,label) in enumerate(curves):
        ax.plot(xs,ys,['o-','s--'][i] if len(xs)<20 else ['-','--'][i],
                lw=1.8,color=['#272727','#135d9e'][i],ms=5,label=label)
    ax.set(xlabel=x,ylabel=y)
    if name=='success':
        ax.set_yticks(range(0,11,2))
        ax.set_xticks(levels)
    if name=='tilt':
        ax.axhline(60,color='gray',ls=':',label='Порог падения')
    if name=='path':
        ax.axvline(.3,color='gray',ls=':',label='Порог по X')
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda v,p:('%g'%v).replace('.',',')))
    ax.grid(alpha=.22)
    if legend:ax.legend(frameon=True,fontsize=10)
    fig.savefig('figures/'+name+'.png',dpi=220)
    plt.close(fig)

Path('figures').mkdir(exist_ok=True)
labels=['Без поправки','С поправкой']
summary=[]
for k in levels:
    for m in (0,1):
        a=group(runs,k,m)
        summary.append([k,m,len(a),int(a[:,3].sum()),int(np.isfinite(a[:,4]).sum()),
                        a[:,5].mean(),abs(a[:,6]).mean(),a[:,8].mean(),100*a[:,9].mean()])
with open('data/summary.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow('k corrected n successes falls mean_x mean_abs_y mean_peak_tilt saturation_pct'.split())
    writer.writerows(summary)
s=np.array(summary)
for name,j,label in [('success',3,'Успешные запуски из 10'),('side',6,'Средний уход вбок, м'),
                     ('sat',8,'Доля отсчётов на пределе, %'),('x',5,'Средняя конечная координата X, м')]:
    graph(name,'Коэффициент ослабления k',label,[(levels,s[m::2,j],labels[m]) for m in (0,1)])
for name,k,i,j,x,y in [('tilt',.35,3,7,'Время, с','Наклон корпуса, °'),
                       ('path',.4,4,5,'Вперёд по X, м','Вбок по Y, м'),
                       ('height',.2,3,6,'Время, с','Высота корпуса, м'),
                       ('walk',.35,3,4,'Время, с','Координата X, м')]:
    lines=[]
    for m in (0,1):
        a=group(trace,k,m)
        a=a[a[:,2]==0]
        lines.append((a[:,i],a[:,j],labels[m]))
    graph(name,x,y,lines)
est = np.genfromtxt('data/estimate.csv',delimiter=',',skip_header=1)
grid = np.unique(est[:,0])
graph('estimate','Оценка k в программе при фактическом k = 0,35','Смещение, м',
      [(grid,[np.mean(abs(est[est[:,0]==v,j])) if j==6 else np.mean(est[est[:,0]==v,j]) for v in grid],label)
       for j,label in [(5,'Среднее X'),(6,'Среднее |Y|')]])
