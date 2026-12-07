from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.chdir(Path(__file__).resolve().parent)
data = pd.read_csv('validation_samples.csv')
joints = [c[:-4] for c in data if c.endswith('_deg') and '_per_' not in c]
tables = {key: [] for key in ['sensitivity','ablation','correlation','angle_bins','interaction']}
for subset, rows in [('dedup',data[data.kept_1deg == 1]), ('all',data)]:
    groups = pd.qcut(rows.radius_cm, 3, labels=['near','middle','far'])
    fig, axes = plt.subplots(6, 2, figsize=(11,18), constrained_layout=True)
    for i,j in enumerate(joints):
        x = rows[j+'_deg']
        for phase in ['before','after']:
            if i < 5:
                for label, part in [('total',rows), *rows.groupby(groups,observed=True)]:
                    v = part[f'{phase}_{j}_mm_per_deg']
                    tables['sensitivity'].append([subset,phase,j,label,len(v),part.radius_cm.min(),part.radius_cm.max(),v.abs().mean(),np.sqrt((v*v).mean()),v.abs().max()])
            signed = rows[phase+'_mm']
            for col,(kind,y) in enumerate([('signed',signed),('absolute',signed.abs())]):
                tables['correlation'].append([subset,j,phase,kind,x.corr(y),x.corr(y,method='spearman')])
                ax = axes[i,col]
                points=ax.scatter(x,y,s=5,alpha=.3,label=phase)
                if x.nunique()>1:
                    domain=np.array([x.min(),x.max()])
                    ax.plot(domain,np.polyval(np.polyfit(x,y,1),domain),color=points.get_facecolor()[0,:3])
                ax.set(xlabel=j+' (deg)',ylabel=kind+' height error (mm)')
            for lower, values in signed.groupby(np.floor(x/10)*10):
                tables['angle_bins'].append([subset,j,phase,lower,lower+10,len(values),values.abs().mean(),values.abs().quantile(.95)])
    axes[0,0].legend()
    fig.savefig('angles_'+subset+'.png',dpi=115)
    plt.close(fig)
    for c in rows.filter(regex='^offset_'):
        v=rows[c]
        tables['ablation'].append([subset,c.split('_')[1],v.abs().mean(),np.sqrt((v*v).mean()),v.abs().max(),v.abs().quantile(.95)])
    base=rows.before_mm
    single=[rows['offset_'+mask+'_mm']-base for mask in ['100','010','001']]
    net=rows.after_mm-base
    tables['interaction'].append([subset,sum(v.abs().mean() for v in single),sum(single).abs().mean(),net.abs().mean(),(net-sum(single)).abs().mean()])
headers=['subset phase joint distance n min_cm max_cm mean_abs rms max_abs','subset mask mae rmse max_abs p95_abs','subset joint phase error pearson spearman','subset joint phase lower_deg upper_exclusive_deg n mae p95_abs','subset sum_individual_abs abs_sum_individual abs_combined nonlinear_mae']
for (key,values),header in zip(tables.items(),headers):
    frame=pd.DataFrame(values,columns=header.split())
    frame.to_csv(key+'.csv',index=False)
    if key=='ablation' or key=='interaction': print(frame.round(2).to_string(index=False))
    if key=='angle_bins': print(frame.query('subset=="dedup" and phase=="after" and n>=15').nlargest(4,'mae'))
    if key=='sensitivity': print(frame.query('subset=="dedup" and phase=="before" and distance=="total"').round(2))
