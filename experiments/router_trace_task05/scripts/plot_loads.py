"""Static scientific figures from validated normal-decode summaries only."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('analysis',type=Path);a=p.parse_args()
s=json.loads((a.analysis/'summary.json').read_text());out=a.analysis/'figures';out.mkdir(exist_ok=False)
scope_label='PILOT SCRIPT TEST | ' if s['scope']=='pilot_analysis_script_smoke' else ''
plt.rcParams.update({'font.size':10,'savefig.dpi':180})
replay=list(csv.DictReader((a.analysis/'expert-layer0-expert0-by-batch.csv').open()))
for file in sorted(a.analysis.glob('heatmap-*.npz')):
 b=int(file.name.split('bs')[1][:3])
 with np.load(file,allow_pickle=False) as z:
  load=z['load'];steps=z['steps'];bid=str(z['batch_id']);assert load.shape==(60,127)
 fig,ax=plt.subplots(figsize=(12,5));im=ax.imshow(load,aspect='auto',origin='lower',interpolation='nearest',extent=[.5,127.5,-.5,59.5],vmin=0,vmax=b,cmap='viridis')
 ax.set(xlabel='Normal decode step (terminal probe excluded)',ylabel='Routed expert ID',title=f'{scope_label}BS={b} | repeat=000 | {bid} | physical layer=0')
 fig.colorbar(im,ax=ax,label='Token load');fig.tight_layout();fig.savefig(out/f'heatmap-bs{b:03d}-layer0.png');fig.savefig(out/f'heatmap-bs{b:03d}-layer0.pdf');plt.close(fig)
 rows=[r for r in replay if r['batch_id']==bid and int(r['batch_size'])==b]
 assert len(rows)==127
 fig,ax=plt.subplots(figsize=(10,3.5));ax.step([int(r['decode_step']) for r in rows],[int(r['token_load']) for r in rows],where='mid',linewidth=1.2)
 ax.set(xlabel='Normal decode step',ylabel='Token load',ylim=(-.3,b+.3),title=f'{scope_label}BS={b} | {bid} | physical layer=0, expert=0')
 ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/f'series-bs{b:03d}-layer0-expert0.png');plt.close(fig)
g=s['groups'];bs=[r['batch_size'] for r in g];x=np.arange(len(g))
fig,axes=plt.subplots(1,2,figsize=(10,4))
axes[0].bar(x,[r['mean_active_experts'] for r in g]);axes[0].set(ylabel='Mean active experts / layer / step',ylim=(0,60))
axes[1].bar(x,[r['zero_load_fraction']*100 for r in g]);axes[1].set(ylabel='Zero-load expert cells (%)',ylim=(0,100))
for ax in axes:ax.set_xticks(x,bs);ax.set_xlabel('Batch size')
fig.suptitle('repeat-000 | normal decode only | all batches and 24 layers');fig.tight_layout();fig.savefig(out/'active-and-zero-load.png');plt.close(fig)
fig,axes=plt.subplots(2,3,figsize=(12,7))
for ax,r in zip(axes.ravel(),g):
 h=r['load_histogram'];ax.bar([v['load'] for v in h],[v['fraction'] for v in h]);ax.set(title=f"BS={r['batch_size']}",xlabel='Token load per expert',ylabel='Fraction of load cells')
fig.suptitle('Load distribution, including zero-load experts; terminal probe excluded');fig.tight_layout();fig.savefig(out/'load-distributions.png');plt.close(fig)
print(f'Created figures in {out}')
