#!/usr/bin/env bash
set -e
cd /data/hermes/yap-phon-audit/gen
D=../g2p/espeak-ng/dictsource
python3 filt.py dump after
cp $D/de_list de_list.withblock; cp $D/it_listx it_listx.withblock
python3 strip.py; ./rebuild.sh; python3 filt.py dump before
cp de_list.withblock $D/de_list; cp it_listx.withblock $D/it_listx
python3 filt.py filter; ./rebuild.sh; python3 filt.py dump final
python3 filt.py report before final
echo DONE
