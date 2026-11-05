@echo off
setlocal
cd /d "%~dp0"
set OMP_NUM_THREADS=1
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
uv sync --frozen --inexact || goto failed
pushd frontend
call npm ci || goto failed
call npm run build || goto failed
popd
echo Open http://127.0.0.1:5173/ when the server is ready. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m softcad
exit /b %errorlevel%
:failed
echo Setup failed. Install uv and Node.js with npm, then run this launcher again.
pause
exit /b 1
