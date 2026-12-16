import json,re,unicodedata
from collections import defaultdict,Counter
V=set("aeiouyæɑɒɔəɚɛɜɪʊʌøœɐɨʉɯɤɵɘɶɞᵻ")
def groups_ref(ipa):
    """-> (n vowel groups, index of stressed group, stressed vowel string) from wiktionary IPA"""
    s=unicodedata.normalize('NFD',ipa.strip('/[]'))
    s=re.sub(r'\(.*?\)','',s)
    gi=-1;stress=None;inv=False;pend=False;gs=[]
    for ch in s:
        if ch=='ˈ': pend=True;inv=False;continue
        if ch in 'ˌ. ‿-': inv=False;continue
        if ch in V:
            if not inv: gs.append(ch);inv=True
            else: gs[-1]+=ch
            if pend: stress=len(gs)-1;pend=False
        elif ch in '\u0303\u032f\u0361ː\u0306\u031e\u031d\u0329\u032a\u0308\u031f\u0320ˑ\u0325\u0339\u031c':
            if inv and ch in '\u0303': gs[-1]+=ch
            if ch=='\u0329' and not inv: gs.append('ə'); continue  # syllabic consonant is a nucleus
            if inv and ch=='\u032f': # nonsyllabic: drop from group
                gs[-1]=gs[-1][:-1]
                if not gs[-1]: gs.pop(); inv=False
        else: inv=False
    return len(gs),stress,(gs[stress] if stress is not None and stress<len(gs) else None)
def groups_yap(lab):
    gs=[];stress=None;inv=False
    for t in lab.split():
        st=t[0]=='ˈ';b=unicodedata.normalize('NFD',t.lstrip('ˈˌ'))
        if b[0] in V:
            if not inv or st: gs.append(b.replace('ː',''));inv=True
            else: gs[-1]+=b.replace('ː','')
            if st and stress is None: stress=len(gs)-1
        else: inv=False
    return len(gs),stress,(gs[stress] if stress is not None else None)
def load_ref(lang):
    ref=defaultdict(list)
    if lang=='rus':
        RV='аеёиоуыэюяАЕЁИОУЫЭЮЯ'
        for line in open('/data/hermes/yap-phon-audit/wx_rus.jsonl'):
            r=json.loads(line)
            for f,tags in r.get('f',[]):
                if 'romanization' in tags or ' ' in f: continue
                f=unicodedata.normalize('NFD',f.lower()).replace('\u0306','\u0306')
                f=unicodedata.normalize('NFC',f.replace('\u0301','\x01'))  # keep й/ё composed
                idx=[];k=-1;plain=''
                for ch in f:
                    if ch=='\x01':
                        if k>=0: idx.append(k)
                        continue
                    plain+=ch
                    if ch in RV: k+=1
                    if ch=='ё': yo=k
                if not idx and 'ё' in plain: idx=[[i for i,c in enumerate([c for c in plain if c in RV]) if c=='ё'][-1]]
                if len(idx)==1 and k>=1: ref[plain].append((k+1,idx[0],None))
    else:
        for line in open(f'/data/hermes/yap-phon-audit/wx_{lang}.jsonl'):
            r=json.loads(line)
            for s in r['s']:
                tags=set(s.get('tags',[]))|set(s.get('raw_tags',[]))
                if lang=='por' and not ({'Brazil'}&tags): continue
                if lang=='spa' and tags and not ({'Latin-America','Mexico'}&tags): continue
                if lang=='eng' and tags and not ({'US','General-American'}&tags): continue
                if lang=='fra' and tags and ({'Canada','Quebec','Louisiana'}&tags): continue
                if lang=='deu' and tags and ({'Austria','Switzerland','Bavarian'}&tags): continue
                for ipa in re.split(r',\s*',s['ipa']):
                    g=groups_ref(ipa)
                    if g[1] is not None: ref[r['w'].lower()].append(g)
    return ref
