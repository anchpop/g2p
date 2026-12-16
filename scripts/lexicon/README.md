# Lexicon entries generated from Wiktionary

The `// BEGIN wiktionary` blocks in the espeak-ng fork's `dictsource/de_list`,
`it_listx` and `ru_list` are generated, not written by hand. These scripts are
the ones that produced them, kept as run (their paths point at the scratch
directory they ran in; adjust `ROOT` in `common.py` and the dump path in
`wx.py`).

1. `wx.py` extracts pronunciations from a Wiktextract dump
   (`raw-wiktextract-data.jsonl.gz`, English entries of each language).
2. `refs.py` reads them: syllable nuclei, the stressed one, its vowel. A word
   is used only where all its Wiktionary pronunciations agree.
3. `deu1.py`/`deu2.py`/`deu3.py`, `ita1.py`, `rus1.py` compare g2p's label for
   each word with that reference and, where they differ, write a dictionary
   entry: a stress-position flag where that is enough, Italian `$alt`/`$alt2`
   for open and close e/o, a full transcription otherwise.
4. `filt.py` rebuilds and keeps an entry only if the word's stress then matches
   the reference and its label is no further from Wiktionary's transcription
   than before. `pipeline.sh` and `final.sh` run the passes in order.

Russian is limited to words that occur in the Yap course sentences.
`../japanese_accents.py` does the same for Japanese accent nuclei from Kanjium.
