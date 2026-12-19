@echo off
call "D:\VS2026\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~dp0"
"D:\llvm\bin\clang-cl.exe" /nologo /O2 /arch:AVX2 /EHsc /Fe:bench_stream.exe bench_stream.cpp
