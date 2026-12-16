#!/usr/bin/env bash
cd /data/hermes/yap-phon-audit/g2p && nix shell nixpkgs#cmake nixpkgs#gnumake -c cargo build --release --features japanese --examples 2>&1 | grep -E "^error|warning: g2p|Finished" -A6 | head -30
