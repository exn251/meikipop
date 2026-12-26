@echo off
setlocal

cmake -S native/hd_worker -B build/hd_worker -A x64 || exit /b 1
cmake --build build/hd_worker --config Release --parallel || exit /b 1

if not exist native\bin mkdir native\bin
copy /Y build\hd_worker\Release\hd_worker.exe native\bin\hd_worker.exe || exit /b 1

echo Built and copied native\bin\hd_worker.exe
