#!/usr/bin/env bash
cd "$(dirname "$0")/.."
[ -f logs/local.pid ] && kill "$(cat logs/local.pid)" 2>/dev/null && echo stopped; rm -f logs/local.pid logs/local.port
