#!/bin/bash
# Script pour lancer Streamlit avec le bon PYTHONPATH
cd "$(dirname "$0")"
export PYTHONPATH="$(pwd):$PYTHONPATH"
streamlit run src/demo/streamlit_app.py --server.port 8501
