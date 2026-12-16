import subprocess,json,re,unicodedata,sys,os
sys.path.insert(0,'/data/hermes/yap-phon-audit')
from refs import load_ref,groups_yap,V
ROOT='/data/hermes/yap-phon-audit'
def g2p_labels(lang,words):
    """word -> label string via the g2p example binary (one word per line)"""
    inp='\n'.join(f'{lang}\t{w}' for w in words)
    out=subprocess.run([ROOT+'/g2p/target/release/examples/ph'],input=inp,capture_output=True,text=True).stdout.split('\n')
    res={};i=0
    while i<len(out):
        if out[i].startswith(lang+'\t') and i+2<len(out) and out[i+2].startswith('   lab: '):
            w=out[i].split('\t')[1];lab=out[i+2][8:]
            if ' | ' not in lab: res[w]=lab
            i+=3
        else: i+=1
    return res
def mnemonics(voice,words):
    out=subprocess.run([ROOT+'/esp','-v',voice,'-x','-q','--sep=/','-f','/dev/stdin'],input='\n\n'.join(words)+'\n',capture_output=True,text=True).stdout.split('\n')
    out=[o.strip() for o in out if o.strip()]
    return dict(zip(words,out)) if len(out)==len(words) else None
def consensus(ref):
    """word -> (ngroups, stress idx, stressed vowel set) keeping only words whose refs agree on groups+stress"""
    res={}
    for w,rs in ref.items():
        if not re.fullmatch(r"[^\W\d_]+",w): continue
        ks={(r[0],r[1]) for r in rs}
        if len(ks)!=1: continue
        n,s=next(iter(ks));res[w]=(n,s,{r[2] for r in rs if r[2]})
    return res
