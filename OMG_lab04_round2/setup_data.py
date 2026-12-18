from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'OMG_retrain'))
import cache_faces
from common import hashes,load,sha,dump
cache_faces.CACHE=HERE.parent/'.cache'/'omg_round2_faces'
def prepare():
    for s in ('validation','train'):
        cache_faces.prepare(s,128)
if __name__=='__main__':
    prepare()
