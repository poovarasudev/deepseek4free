#!/bin/bash

# Make sure to run this script from the workspace root (or set PYTHONPATH appropriately)
# e.g., DEEPSEEK_AUTH_TOKEN="your_token" ./examples/test_cases/run_all.sh

echo "Running all DeepSeek4Free test cases..."
echo "----------------------------------------"

if [ -z "$DEEPSEEK_AUTH_TOKEN" ]; then
    echo "DEEPSEEK_AUTH_TOKEN is not set. Please set it before running this script."
    exit 1
fi

export PYTHONPATH="src:$PYTHONPATH"

CASES=(
    "case_01_base_chat.py"
    "case_02_search_only.py"
    "case_03_thinking_only.py"
    "case_04_thinking_and_search.py"
    "case_05_streaming_thinking_search.py"
    "case_06_async_streaming_all.py"
    "case_07_native_sessions.py"
)

for case_file in "${CASES[@]}"; do
    echo "================================================="
    echo "Running $case_file..."
    echo "================================================="
    python "examples/test_cases/$case_file"
    echo -e "\n\n"
done

echo "All tests finished!"
