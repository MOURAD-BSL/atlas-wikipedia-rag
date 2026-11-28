@echo off
REM ATLAS launcher. Safe to double-click or run from a terminal.
setlocal
cd /d "%~dp0"

set "PYTHON_EXE="
where python >nul 2>nul
if not errorlevel 1 set "PYTHON_EXE=python"
if not defined PYTHON_EXE (
    where py >nul 2>nul
    if not errorlevel 1 set "PYTHON_EXE=py -3"
)
if not defined PYTHON_EXE (
    echo [Atlas] Python was not found.
    echo Install Python 3.11 or newer from https://www.python.org/downloads/windows/
    echo During setup, enable "Add python.exe to PATH", then double-click this file again.
    goto :failed
)
%PYTHON_EXE% -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if errorlevel 1 (
    echo [Atlas] Python 3.11 or newer is required. Install a current Python version and try again.
    goto :failed
)

if not exist ".venv\Scripts\python.exe" (
    echo [Atlas] Creating virtual environment .venv ...
    %PYTHON_EXE% -m venv .venv
    if errorlevel 1 (
        echo [Atlas] Could not create .venv. Check that Python 3.11 or newer is installed.
        goto :failed
    )
)

set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"

REM Install requirements when a core package is missing, Gemini is too old, or the local video decoder is absent.
"%PYTHON_EXE%" -c "import streamlit, chromadb, sentence_transformers, google.genai, dotenv, plotly, pandas, numpy, matplotlib, requests, bs4, pypdf, docx, openpyxl, PIL, pytesseract, pypdfium2, cv2; from importlib.metadata import version; from packaging.version import Version; raise SystemExit(0 if Version(version('google-genai')) >= Version('1.55.0') else 1)" 2>nul
if errorlevel 1 (
    echo [Atlas] Installing requirements. The first run can take a few minutes ...
    "%PYTHON_EXE%" -m pip install --upgrade pip
    if errorlevel 1 (
        echo [Atlas] Could not update pip. Check your internet connection and try again.
        goto :failed
    )
    "%PYTHON_EXE%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Atlas] Dependency installation failed. Check the error above and your internet connection.
        goto :failed
    )
)

if not exist ".env" (
    copy /y ".env.example" ".env" >nul
    echo [Atlas] Created .env from .env.example.
    echo         Add your Gemini key to .env, then restart for generated answers.
)
"%PYTHON_EXE%" -c "from dotenv import dotenv_values; import sys; key=dotenv_values('.env').get('GEMINI_API_KEY', '').strip(); sys.exit(0 if key and not key.casefold().startswith('your_') else 1)"
if errorlevel 1 echo [Atlas] Gemini API key is not configured. Add GEMINI_API_KEY to .env; the app will open in retrieval-only mode for now.

REM Build the vector index only if it does not exist yet. An existing index is never rebuilt here.
if not exist "vector_store\manifest.json" (
    echo [Atlas] No vector index found. Building it once; the first run downloads the embedding model ...
    "%PYTHON_EXE%" build_index.py
    if errorlevel 1 (
        echo [Atlas] Index build failed. Check the error above. The first build needs internet access for MiniLM.
        goto :failed
    )
)

echo [Atlas] Starting the website at http://localhost:8501
echo [Atlas] Your browser will open when Streamlit is ready. Keep this window open while using Atlas.
"%PYTHON_EXE%" -m streamlit run app.py --server.headless false --browser.gatherUsageStats false
if errorlevel 1 (
    echo [Atlas] Streamlit stopped with an error. Check the message above.
    goto :failed
)
exit /b 0

:failed
echo.
echo [Atlas] Startup did not complete. This window will stay open so you can read the error.
pause
exit /b 1
