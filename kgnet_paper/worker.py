"""Fresh-interpreter worker for the recorded supplementary offline profile."""
import argparse
from . import runtime

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True);p.add_argument('--domain',required=True)
    p.add_argument('--q',type=int,required=True);p.add_argument('--K',type=int,required=True)
    p.add_argument('--repeat',type=int,required=True);p.add_argument('--destination',required=True)
    p.add_argument('--launch-tick',type=float,required=True)
    a=p.parse_args();runtime.revision(a.root)
    import e2_profile
    e2_profile.worker(a.root,a.domain,a.q,a.K,a.repeat,a.destination,a.launch_tick)

if __name__=='__main__':main()
