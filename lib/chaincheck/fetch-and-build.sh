#!/bin/bash

source ../base-build-functions.sh
dirname="chaincheck"

branchorcommit="e67efc0ef9824d0bd085f86ba257f2430154028e" # updated 2026-12-08
fetch_and_extract $dirname CMakeLists.txt https://github.com/domschrei/chaincheck/archive/${branchorcommit}.zip

echo "[$dirname] Building ..."
cmake -B build
cmake --build build
echo "[$dirname] Build complete"

if ! [ -z "$1" ]; then
    echo "[$dirname] cp build/proof_checker $1/chaincheck"
    cp build/proof_checker "$1/chaincheck"
fi
