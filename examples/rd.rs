use std::io::BufRead;
// stdin: code \t word \t reading \t carrier-with-{} ; prints the labels for the word
fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 { continue }
        let (code, word, reading, carrier) = (f[0], f[1], f[2], f[3]);
        let lang = match code {
            "spa" => g2p::Language::SpanishLatinAmerica,
            "spa-es" => g2p::Language::SpanishEuro,
            c => g2p::Language::from_code(c).expect("lang"),
        };
        let start = carrier.find("{}").unwrap();
        let text = carrier.replace("{}", word);
        let readings = [g2p::Reading { start, end: start + word.len(), reading: reading.to_owned() }];
        let hints = g2p::Hints { readings: &readings, words: &[] };
        match g2p::phonemize_with(lang, &text, &hints) {
            Ok(p) => {
                let mut out = Vec::new();
                for (i, ph) in p.phonemes.iter().enumerate() {
                    let (s, e) = p.phoneme_text_spans.get(i).copied().unwrap_or((0, 0));
                    if s < start + word.len() && e > start {
                        let st = match p.stress.get(i) { Some(g2p::Stress::Primary) => "ˈ", Some(g2p::Stress::Secondary) => "ˌ", _ => "" };
                        out.push(format!("{}{}", st, ph.as_str()));
                    }
                }
                println!("{}\t{}\t{}\t{}\t{}", code, word, reading, out.join(" "), p.raw);
            }
            Err(e) => println!("{}\t{}\t{}\tERR {}\t", code, word, reading, e),
        }
    }
}
