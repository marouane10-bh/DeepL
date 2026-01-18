@echo off
REM Script pour lancer Streamlit avec le bon PYTHONPATH
cd /d "%~dp0"
set PYTHONPATH=%CD%;%PYTHONPATH%
streamlit run src/demo/streamlit_app.py --server.port 8501
