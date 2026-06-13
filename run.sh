#!/bin/bash
set -e
echo "Installing dependencies..."
pip install -r requirements.txt
echo ""
echo "Starting FeedRank v3 — open http://localhost:8000"
echo ""
cd backend
python -m uvicorn main:app --reload --port 8000
