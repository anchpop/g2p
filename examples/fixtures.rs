//! Rewrites tests/fixtures/default-responses.jsonl from default-requests.jsonl.
fn main() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
    let requests = std::fs::read_to_string(format!("{dir}default-requests.jsonl")).unwrap();
    let mut out = String::new();
    for request in requests.lines() {
        let request: serde_json::Value = serde_json::from_str(request).unwrap();
        let language = serde_json::from_value(request["lang"].clone()).unwrap();
        let output = g2p::phonemize(language, request["text"].as_str().unwrap()).unwrap();
        let mut value = serde_json::to_value(&output).unwrap();
        value["stress"] =
            serde_json::to_value(output.stress.iter().map(|s| s.code()).collect::<Vec<_>>())
                .unwrap();
        out.push_str(&serde_json::to_string(&value).unwrap());
        out.push('\n');
    }
    std::fs::write(format!("{dir}default-responses.jsonl"), out).unwrap();
}
