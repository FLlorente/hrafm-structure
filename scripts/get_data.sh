#!/bin/bash
# Downloads the challenge data (~183 MB) from the organisers' public BNL Box share into data/raw/.
# usage: bash scripts/get_data.sh [zenodo]     "zenodo" also fetches the 705 MB meteorite archive (only gxsm.py and inventory.py need it)
set -e
cd "$(dirname "$0")/.."
B=https://bnlbox.sdcc.bnl.gov/public.php/dav/files/KYHRaHm9jJLqWpr     # share page: https://bnlbox.sdcc.bnl.gov/index.php/s/KYHRaHm9jJLqWpr
D=data/raw/bnlbox_20261215; P=data/raw/extracted/HRAFM-exp-images
mkdir -p $D/unpacked $P
[ -s $D/nc-sources.txt ] || curl -fsS -o $D/nc-sources.txt "$B/nc-sources.txt"
for f in PTCDA TOAT_exp TOAT-Cl-2Br H2Pc meteorite0 meteorite1 meteorite2; do
  unzip -tq $D/$f.zip >/dev/null 2>&1 || { echo "downloading $f"; curl -fsS -o $D/$f.zip "$B/$f/?accept=zip"; }
  unzip -qo $D/$f.zip -d $D/unpacked
done
for f in PTCDA TOAT_exp; do mkdir -p $P/$f; cp $D/unpacked/$f/*.png $P/$f/; done
if [ "$1" = zenodo ]; then
  Z=data/raw/zenodo_18891055; U=https://zenodo.org/api/records/18891055/files; mkdir -p $Z/maps
  for f in MurchisonAcetonHRAFMMaps.zip Formulas-CnHnNnOn-DBE-Acetone.txt; do [ -s $Z/$f ] || curl -fsSL -o $Z/$f "$U/$f/content"; done
  unzip -qo $Z/MurchisonAcetonHRAFMMaps.zip -d $Z/maps
fi
echo "data ready in data/raw/"
