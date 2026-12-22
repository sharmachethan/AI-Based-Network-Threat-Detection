"""Create PNG diagnostics from existing Stage 3 CSV reports; never reruns experiments."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--reports-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, default=None)
    a=p.parse_args(); src=a.reports_dir; out=a.output_dir or src / 'plots'; out.mkdir(parents=True,exist_ok=True)
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(f"ERROR: matplotlib is required to create PNGs. Install it with `python -m pip install matplotlib`. Details: {exc}")
    agg_path=src/'aggregate_summary.csv'; max_path=src/'per_repetition_max_feature.csv'; shift_path=src/'controlled_shift_results.csv'
    if not agg_path.exists(): raise SystemExit(f'Missing required CSV: {agg_path}')
    agg=pd.read_csv(agg_path)
    for metric,sub in agg.groupby('metric'):
        fig,ax=plt.subplots(figsize=(9,5))
        for sm,g in sub.groupby('smoothing'):
            g=g.sort_values('batch_size'); ax.plot(g.batch_size,g['mean'],marker='o',label=f'alpha={sm}')
        ax.set_xscale('log'); ax.set_xlabel('Batch size'); ax.set_ylabel(f'Mean {metric}'); ax.set_title(f'Stage 3 mean {metric} by batch size'); ax.grid(True,alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{metric}_mean_by_batch.png',dpi=160); plt.close(fig)
    if max_path.exists():
        d=pd.read_csv(max_path); d=d[d.metric=='psi']
        if not d.empty:
            groups=[]; labels=[]
            for (n,sm),g in d.groupby(['batch_size','smoothing'],sort=True): groups.append(g.max_feature_value.dropna().to_numpy()); labels.append(f'{n}\n{sm}')
            fig,ax=plt.subplots(figsize=(11,5)); ax.boxplot(groups,showfliers=False); ax.set_xticks(range(1,len(labels)+1),labels); ax.set_xlabel('Batch size / smoothing'); ax.set_ylabel('Maximum feature PSI'); ax.set_title('Maximum PSI across features per repetition'); ax.grid(True,axis='y',alpha=.3); fig.tight_layout(); fig.savefig(out/'max_feature_psi_boxplot.png',dpi=160); plt.close(fig)
    if shift_path.exists():
        d=pd.read_csv(shift_path)
        if {'shift_type','magnitude','psi'}.issubset(d.columns):
            kinds=list(d.shift_type.dropna().unique()); fig,axes=plt.subplots(max(1,len(kinds)),1,figsize=(10,max(4,3*len(kinds))),squeeze=False)
            for ax,kind in zip(axes[:,0],kinds):
                sub=d[d.shift_type==kind]
                for feature,g in sub.groupby('feature'): ax.plot(g.magnitude,g.psi,marker='o',label=feature)
                ax.set_title(kind); ax.set_xlabel('Requested magnitude'); ax.set_ylabel('PSI'); ax.grid(True,alpha=.3); ax.legend(fontsize=7)
            fig.tight_layout(); fig.savefig(out/'controlled_shift_diagnostics.png',dpi=160); plt.close(fig)
    print(f'Created plots in {out.resolve()}')
if __name__=='__main__': main()
