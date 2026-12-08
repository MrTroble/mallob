#!/bin/bash

source ../base-build-functions.sh
dirname="PalRUP-Check"

branchorcommit="e67efc0ef9824d0bd085f86ba257f2430154028e" # updated 2026-12-08
fetch_and_extract $dirname CMakeLists.txt https://github.com/rubenGoetz/PalRUP-Check/archive/${branchorcommit}.zip

sed -i 's/-Werror/-Wno-strict-prototypes/g' CMakeLists.txt

echo "[$dirname] Building ..."
mkdir -p build
cd build
cmake ..
make
cd ..
echo "[$dirname] Build complete"

if ! [ -z "$1" ]; then
    echo "[$dirname] cp compress-proof.sh $1/"
    cp compress-proof.sh "$1/"
fi
