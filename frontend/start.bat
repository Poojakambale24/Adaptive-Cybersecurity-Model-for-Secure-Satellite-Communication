@echo off
cd /d "%~dp0"
echo Open http://127.0.0.1:5500 in your browser.
where py >nul 2>nul
if %errorlevel%==0 (
  py -m http.server 5500 --bind 127.0.0.1
) else (
  python -m http.server 5500 --bind 127.0.0.1
)
pause
