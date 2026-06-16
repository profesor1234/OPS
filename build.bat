@echo off
REM ================================================================
REM  build.bat  –  Opstan GPU Miner (Windows / GTX 10xx sm_61)
REM  Run from: x64 Native Tools Command Prompt for VS 2022
REM  Requires: CUDA Toolkit 11.8
REM ================================================================

set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
set OUT=opstan_miner.exe

echo [1/2] Compiling CUDA kernel (sm_61)...
nvcc -arch=sm_61 -O3 --use_fast_math ^
     -Xptxas=-v,-warn-spills ^
     -Xcompiler /O2 ^
     -I"%CUDA_PATH%\include" ^
     -c opstan_gpu.cu -o opstan_gpu.obj
if errorlevel 1 ( echo CUDA compile FAILED & exit /b 1 )

echo [2/2] Compiling C++ host...
cl /O2 /EHsc /std:c++17 ^
   opstan_miner.cpp opstan_gpu.obj ^
   /Fe:%OUT% ^
   /I"%CUDA_PATH%\include" ^
   /link ws2_32.lib ^
   "%CUDA_PATH%\lib\x64\cudart.lib"
if errorlevel 1 ( echo C++ compile FAILED & exit /b 1 )

echo.
echo ===  Build OK: %OUT%  ===
echo Run: %OUT% 188.137.225.141 4444 YOUR_ADDRESS
