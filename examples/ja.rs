use std::io::BufRead;
// stdin: text per line. stdout: text \t phrases as "moras:nucleus" joined by space \t withheld
fn main() {
    for line in std::io::stdin().lock().lines() {
        let text = line.unwrap();
        match g2p::phonemize(g2p::Language::Japanese, &text) {
            Ok(p) => {
                let mut ph: Vec<(u32, u32, u32)> = Vec::new();
                for x in p.pitch.iter().flatten() {
                    let k = (x.phrase as u32, x.mora as u32, x.nucleus as u32);
                    match ph.last_mut() { Some(l) if l.0 == k.0 => { l.1 = l.1.max(k.1); } _ => ph.push(k) }
                }
                let s: Vec<String> = ph.iter().map(|x| format!("{}:{}", x.1, x.2)).collect();
                println!("{}\t{}\t{}\t{}", text, s.join(" "), p.accent_withheld.clone().unwrap_or_default(), p.phonemes.iter().map(|x| x.as_str()).collect::<Vec<_>>().join(" "));
            }
            Err(e) => println!("{}\tERR\t{}\t", text, e),
        }
    }
}
