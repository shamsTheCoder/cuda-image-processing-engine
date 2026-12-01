CUDA Image Processing Engine — Portable Release Archive
======================================================

Project: CUDA Image Processing Engine (C++17 & NVIDIA CUDA)
Purpose: Modular CPU/CUDA image processing and GPU compute engine with reusable
         ExecutionContext memory management, Nsight-guided shared-memory kernels,
         GoogleTest parity suites, and Tesla T4 benchmarks across 12 operations.
Archive Prepared: 2026-11-30
License: MIT License (see LICENSE; Copyright (c) 2026 Shams Tabrez Khan)

Extraction Instructions (Destination PC)
----------------------------------------
Create a clean directory and extract the archive into it (archive files are
stored at the ZIP root alongside this TRANSFER_README.txt):

  Linux / macOS:
    mkdir cuda-image-processing-engine
    unzip cuda-image-processing-engine-release.zip -d cuda-image-processing-engine
    cd cuda-image-processing-engine

  Windows (PowerShell):
    Expand-Archive -Path cuda-image-processing-engine-release.zip -DestinationPath cuda-image-processing-engine
    cd cuda-image-processing-engine

Verify Checksum Before Inspecting:
  sha256sum -c cuda-image-processing-engine-release.zip.sha256      # Linux
  shasum -a 256 -c cuda-image-processing-engine-release.zip.sha256  # macOS

Pre-Publication & GitHub Workflow Reminders
-------------------------------------------
1. Inspect the extracted repository before initializing Git:
   - Confirm .gitignore, LICENSE, README.md, source directories, tests, and
     results/ match your expectations.
   - Delete TRANSFER_README.txt before committing if you do not want transfer
     instructions tracked in your public GitHub repository.
2. Perform Git initialization, remote setup, and publishing ONLY on the
   destination PC:
     git init -b main
     git status
     git add .
     git commit -m "Initial release: CUDA Image Processing Engine"
     git remote add origin <your-github-repo-url>
     git push -u origin main
3. Do not commit local build directories (build/), .env files, kaggle.json, or
   API credentials.

Build Quick Reference
---------------------
- NVIDIA CUDA build:
    cmake -S . -B build -DENABLE_CUDA=ON -DBUILD_TESTS=ON
    cmake --build build -j4
    ctest --test-dir build --output-on-failure
- CPU-only build (non-NVIDIA systems):
    cmake -S . -B build -DENABLE_CUDA=OFF -DBUILD_TESTS=ON
    cmake --build build -j4
    ctest --test-dir build --output-on-failure
