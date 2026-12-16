@echo off
setlocal
set "GIT_BASH=%ProgramFiles%\Git\bin\bash.exe"
if exist "%GIT_BASH%" (
    "%GIT_BASH%" "%~dp0run.sh" %*
    exit /b %ERRORLEVEL%
)
if exist "%ProgramFiles(x86)%\Git\bin\bash.exe" (
    "%ProgramFiles(x86)%\Git\bin\bash.exe" "%~dp0run.sh" %*
    exit /b %ERRORLEVEL%
)
echo Error: Git Bash was not found. Run ./run.sh from Git Bash, or install Git for Windows.
exit /b 1
