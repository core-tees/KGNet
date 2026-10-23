"""Plot explicitly selected numeric CSV columns; this is archive replay, not a solve."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv',type=Path);p.add_argument('--x',required=True);p.add_argument('--y',required=True)
    p.add_argument('--group');p.add_argument('--logx',action='store_true');p.add_argument('--logy',action='store_true')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    frame=pd.read_csv(a.csv);fig,axis=plt.subplots(figsize=(5,3.6))
    groups=frame.groupby(a.group) if a.group else [(None,frame)]
    for label,data in groups:
        data=data.sort_values(a.x);axis.plot(data[a.x],data[a.y],marker='o',markersize=3,label=str(label))
    if a.logx:axis.set_xscale('log')
    if a.logy:axis.set_yscale('log')
    axis.set_xlabel(a.x);axis.set_ylabel(a.y);axis.grid(False)
    if a.group:axis.legend(frameon=True,fontsize=8)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(a.output,dpi=600,bbox_inches='tight');plt.close(fig)
    print(f'Saved {a.output}; archive replot only, no new numerical claim.')

if __name__=='__main__':main()
