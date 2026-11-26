//! Supplied readings for espeak languages: the word is pronounced as given,
//! the rest of the utterance as espeak computes it.
use g2p::{Error, Hints, Language, Reading, phonemize, phonemize_with};

fn with_readings(
    language: Language,
    text: &str,
    readings: &[(&str, &str)],
) -> Result<g2p::Phonemized, Error> {
    let readings: Vec<_> = readings
        .iter()
        .map(|(word, reading)| {
            let start = text.find(word).unwrap();
            Reading {
                start,
                end: start + word.len(),
                reading: reading.to_string(),
            }
        })
        .collect();
    phonemize_with(
        language,
        text,
        &Hints {
            readings: &readings,
            ..Hints::default()
        },
    )
}

/// Each word's phonemes, stress-marked, by the text it was spoken from.
fn words(text: &str, p: &g2p::Phonemized) -> Vec<(String, String)> {
    p.word_spans
        .iter()
        .zip(&p.word_text_spans)
        .map(|(&(start, end), &(from, to))| {
            let phones = (start..end)
                .map(|i| {
                    let mark = match p.stress[i] {
                        g2p::Stress::Primary => "ˈ",
                        g2p::Stress::Secondary => "ˌ",
                        g2p::Stress::None => "",
                    };
                    format!("{mark}{}", p.phonemes[i])
                })
                .collect::<Vec<_>>()
                .join(" ");
            (text[from..to].to_string(), phones)
        })
        .collect()
}

fn word<'a>(words: &'a [(String, String)], text: &str) -> &'a str {
    &words.iter().find(|(w, _)| w == text).unwrap().1
}

#[test]
fn a_reading_replaces_only_its_word() {
    let text = "I read the letter yesterday.";
    let plain = words(text, &phonemize(Language::English, text).unwrap());
    for (reading, expected) in [("ɹ ˈɛ d", "ɹ ˈɛ d"), ("ɹ ˈiː d", "ɹ ˈiː d")] {
        let read = words(
            text,
            &with_readings(Language::English, text, &[("read", reading)]).unwrap(),
        );
        assert_eq!(word(&read, "read"), expected, "{read:?}");
        for ((w, phones), (plain_w, plain_phones)) in read.iter().zip(&plain) {
            assert_eq!(w, plain_w);
            if w != "read" {
                assert_eq!(phones, plain_phones, "{w}");
            }
        }
    }
}

#[test]
fn a_dictionary_phrase_that_agrees_is_kept() {
    // espeak's "wind up" phrase stresses the particle; a reading that agrees
    // with the phrase keeps it.
    let text = "We'll wind up in jail.";
    let plain = words(text, &phonemize(Language::English, text).unwrap());
    let read = words(
        text,
        &with_readings(Language::English, text, &[("wind", "w ˈaɪ n d")]).unwrap(),
    );
    assert_eq!(read, plain);
    // One that disagrees is still honored.
    let wind = words(
        text,
        &with_readings(Language::English, text, &[("wind", "w ˈɪ n d")]).unwrap(),
    );
    assert_eq!(word(&wind, "wind"), "w ˈɪ n d", "{wind:?}");
}

#[test]
fn a_phrase_from_an_earlier_word_honors_readings_it_agrees_with() {
    // espeak's "in a row" phrase starts at "in" and takes in "row".
    let text = "Six wins in a row.";
    let plain = words(text, &phonemize(Language::English, text).unwrap());
    let agree = with_readings(Language::English, text, &[("row", "ɹ ˈoʊ")]).unwrap();
    assert_eq!(words(text, &agree), plain);
    assert!(matches!(
        with_readings(Language::English, text, &[("row", "ɹ ˈaʊ")]),
        Err(Error::Unlabelable(code)) if code.starts_with("reading_not_a_word")
    ));
}

#[test]
fn readings_carry_stress() {
    let text = "They record a new record.";
    let first = text.find("record").unwrap();
    let second = text.rfind("record").unwrap();
    let readings = [
        Reading {
            start: first,
            end: first + 6,
            reading: "ɹ ə k ˈɔːɹ d".into(),
        },
        Reading {
            start: second,
            end: second + 6,
            reading: "ɹ ˈɛ k ɚ d".into(),
        },
    ];
    let p = phonemize_with(
        Language::English,
        text,
        &Hints {
            readings: &readings,
            ..Hints::default()
        },
    )
    .unwrap();
    let w = words(text, &p);
    let records: Vec<_> = w
        .iter()
        .filter(|(t, _)| t == "record")
        .map(|(_, p)| p.as_str())
        .collect();
    assert_eq!(records, ["ɹ ə k ˈɔːɹ d", "ɹ ˈɛ k ɚ d"], "{w:?}");
}

#[test]
fn a_capitalized_word_takes_its_reading() {
    let text = "Polish the silver.";
    let w = words(
        text,
        &with_readings(Language::English, text, &[("Polish", "p ˈɑː l ɪ ʃ")]).unwrap(),
    );
    assert_eq!(word(&w, "Polish"), "p ˈɑː l ɪ ʃ", "{w:?}");
}

#[test]
fn other_espeak_languages_take_readings() {
    // fils: sons /fis/, threads /fil/.
    let text = "Les fils sont emmêlés.";
    let w = words(
        text,
        &with_readings(Language::French, text, &[("fils", "f i l")]).unwrap(),
    );
    assert_eq!(word(&w, "fils").replace('ˈ', ""), "f i l", "{w:?}");
}

#[test]
fn readings_that_cannot_be_honored_are_refused() {
    let refused = |text: &str, word: &str, reading: &str| match with_readings(
        Language::English,
        text,
        &[(word, reading)],
    ) {
        Err(Error::Unlabelable(code)) => code.split(':').next().unwrap().to_string(),
        Err(Error::UnknownPhoneme(_)) => "unknown_phoneme".into(),
        other => panic!("{other:?}"),
    };
    assert_eq!(refused("I read it.", "rea", "ɹ ˈɛ"), "reading_not_a_word");
    assert_eq!(refused("I read it.", "read", "ɹ ˈɛ #"), "unknown_phoneme");
    assert_eq!(
        refused("I read it.", "read", "dz ˈɛ d"),
        "reading_unsayable"
    );
    assert_eq!(refused("I read it.", "read", " "), "reading_invalid");
    let hindi = phonemize_with(
        Language::Hindi,
        "यह",
        &Hints {
            readings: &[Reading {
                start: 0,
                end: 6,
                reading: "j ə h".into(),
            }],
            ..Hints::default()
        },
    );
    assert!(
        matches!(hindi, Err(Error::Unlabelable(code)) if code.starts_with("readings_unsupported"))
    );
}
