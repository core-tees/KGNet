"""Explicitly fetch the pinned author source; no upstream source is relicensed."""
import argparse
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/q1sun/SgEncd_Green_Function.git'
COMMIT='b867c0e3991ce448c8f9e9a8fc75df01f6181252'

def main():
    p=argparse.ArgumentParser();p.add_argument('--sun',action='store_true',required=True)
    p.parse_args();target=ROOT/'external/SgEncd_Green_Function'
    target.parent.mkdir(exist_ok=True)
    if not target.exists():subprocess.run(['git','clone',URL,str(target)],check=True)
    status=subprocess.check_output(['git','-C',str(target),'status','--porcelain'],text=True)
    if status.strip():raise RuntimeError('Upstream checkout has local edits; retained without resetting')
    subprocess.run(['git','-C',str(target),'checkout','--detach',COMMIT],check=True)
    found=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
    if found!=COMMIT:raise RuntimeError('Pinned source revision mismatch')
    print(f'Pinned upstream source ready: {target}\n{found}\nNot covered by the KGNet MIT license.')

if __name__=='__main__':main()
