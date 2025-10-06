#!/bin/bash
# Wrapper script to run comparison from LLM_JUDGE directory
# This ensures the .env file is properly loaded

cd "$(dirname "$0")" || exit 1

echo "Running comparison script from $(pwd)"
echo "Loading environment from .env file..."

python3 run_comparison.py "$@"
