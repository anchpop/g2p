from common import ROOT
for f,B,E in (('de_list','// BEGIN wiktionary stress','// END wiktionary stress\n'),('it_listx','// BEGIN wiktionary lexicon','// END wiktionary lexicon\n')):
    p=ROOT+'/g2p/espeak-ng/dictsource/'+f;s=open(p,encoding='utf-8').read()
    if B in s: s=s[:s.index(B)]+s[s.index(E)+len(E):];open(p,'w',encoding='utf-8').write(s);print('stripped',f)
