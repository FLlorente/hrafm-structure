#!/bin/bash
# Creates the `hrafm` conda env. Needed on Apple Silicon: the ppafm 0.4.1 arm64 wheel ships without its compiled C++ libraries.
set -e
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n hrafm -c conda-forge --override-channels python=3.12 numpy scipy matplotlib scikit-image scikit-learn \
  netcdf4 xarray h5py rdkit ase pyopencl pocl ocl_icd_wrapper_apple jupyterlab ipykernel cxx-compiler llvm-openmp make pip pyscf
conda activate hrafm
pip install ppafm==0.4.1
cd "$CONDA_PREFIX/lib/python3.12/site-packages/ppafm/cpp"
for m in ProbeParticle GridUtils fitting fitSpline; do
  [ -f ${m}_lib.so ] || "$CONDA_PREFIX/bin/clang++" -std=c++17 -O3 -fPIC -fopenmp -shared -o ${m}_lib.so $m.cpp \
    -I"$CONDA_PREFIX/include" -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib"
done
