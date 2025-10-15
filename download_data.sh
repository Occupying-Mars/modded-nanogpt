#!/bin/bash
# Download and prepare FineWeb dataset

set -e

echo "=========================================="
echo "Downloading FineWeb Dataset"
echo "=========================================="
echo ""
echo "This will download ~20GB of data and process it."
echo "Estimated time: 30-60 minutes depending on internet speed"
echo ""

read -p "Continue? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    echo "Cancelled."
    exit 1
fi

echo ""
echo "Starting download and processing..."
python data/fineweb.py --version 10B

echo ""
echo "=========================================="
echo "✓ Dataset ready!"
echo "=========================================="
echo ""
echo "Data saved to: data/fineweb10B/"
echo ""
echo "Next steps:"
echo "  1. Download teacher: python download_model.py"
echo "  2. Train DSA: python train.py --teacher-checkpoint teacher.pt"

