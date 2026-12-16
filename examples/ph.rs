use std::io::BufRead;
fn main() {
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let Some((code, text)) = line.split_once('\t') else { continue };
        let lang = match code {
            "spa" => g2p::Language::SpanishLatinAmerica,
            "spa-es" => g2p::Language::SpanishEuro,
            "por-pt" => g2p::Language::PortugueseEuro,
            c => g2p::Language::from_code(c).expect("lang"),
        };
        match g2p::phonemize(lang, text) {
            Ok(p) => {
                let mut words = Vec::new();
                for &(a, b) in &p.word_spans {
                    let w: Vec<String> = (a..b).map(|i| {
                        let s = match p.stress.get(i) { Some(g2p::Stress::Primary) => "ˈ", Some(g2p::Stress::Secondary) => "ˌ", _ => "" };
                        format!("{}{}", s, p.phonemes[i].as_str())
                    }).collect();
                    words.push(w.join(" "));
                }
                println!("{}\t{}\n   raw: {}\n   lab: {}", code, text, p.raw, words.join(" | "));
            }
            Err(e) => println!("{}\t{}\tERR {}", code, text, e),
        }
    }
}
