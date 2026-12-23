#!/bin/bash
# test-api.sh - Test script for WhisperX ASR API

# Configuration
HOST=${1:-"localhost"}
PORT=${2:-"9000"}
BASE_URL="http://${HOST}:${PORT}"
# Set API_KEY in the environment when the service requires a key.
AUTH=()
[ -n "${API_KEY}" ] && AUTH=(-H "Authorization: Bearer ${API_KEY}")

echo "========================================"
echo "WhisperX ASR API Test Script"
echo "========================================"
echo "Testing endpoint: ${BASE_URL}"
echo ""

# Test 1: Health Check
echo "Test 1: Health Check"
echo "--------------------"
response=$(curl -s "${BASE_URL}/health")
if [ $? -eq 0 ]; then
    echo "✓ Health check successful"
    echo "Response: ${response}"
else
    echo "✗ Health check failed"
    echo "Error: Cannot connect to ${BASE_URL}"
    exit 1
fi
echo ""

# Test 2: Root Endpoint
echo "Test 2: Root Endpoint"
echo "--------------------"
response=$(curl -s "${BASE_URL}/")
if [ $? -eq 0 ]; then
    echo "✓ Root endpoint successful"
    echo "Response: ${response}"
else
    echo "✗ Root endpoint failed"
fi
echo ""

# Test 3: API Documentation
echo "Test 3: API Documentation"
echo "------------------------"
echo "Visit ${BASE_URL}/docs for interactive API documentation"
echo ""

# Test 4: Sample Transcription (if audio file provided)
if [ -f "$3" ]; then
    echo "Test 4: Sample Transcription"
    echo "---------------------------"
    echo "Testing with file: $3"

    response=$(curl -s "${AUTH[@]}" -X POST "${BASE_URL}/asr?language=en&model=small&output_format=json&enable_diarization=false" \
        -F "audio_file=@$3")

    if [ $? -eq 0 ]; then
        echo "✓ Transcription successful"
        echo "Response preview:"
        echo "${response}" | head -c 500
        echo "..."
    else
        echo "✗ Transcription failed"
        echo "Error: ${response}"
    fi
else
    echo "Test 4: Sample Transcription"
    echo "---------------------------"
    echo "⚠ Skipped - No audio file provided"
    echo "Usage: $0 [host] [port] [audio_file.mp3]"
fi
echo ""

echo "========================================"
echo "Test Summary"
echo "========================================"
echo "Endpoint: ${BASE_URL}"
echo "All basic tests completed"
echo ""
echo "To test transcription, run:"
echo "  $0 ${HOST} ${PORT} path/to/audio.mp3"
echo ""
