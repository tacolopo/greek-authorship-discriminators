#!/bin/bash
set -euo pipefail

SWAP_SIZE_GB="${1:-8}"
SWAP_FILE="/swapfile"

echo "Setting up ${SWAP_SIZE_GB}GB swap file..."

if [ -f "$SWAP_FILE" ]; then
    echo "Swap file already exists. Removing old swap..."
    sudo swapoff "$SWAP_FILE" 2>/dev/null || true
    sudo rm -f "$SWAP_FILE"
fi

echo "Creating ${SWAP_SIZE_GB}GB swap file (this may take a minute)..."
sudo fallocate -l "${SWAP_SIZE_GB}G" "$SWAP_FILE"
sudo chmod 600 "$SWAP_FILE"
sudo mkswap "$SWAP_FILE"
sudo swapon "$SWAP_FILE"

echo ""
echo "✓ Swap enabled:"
free -h
echo ""
echo "To make swap permanent across reboots, add this to /etc/fstab:"
echo "$SWAP_FILE none swap sw 0 0"
echo ""
echo "Optional: Adjust swappiness (lower = less aggressive swap usage):"
echo "  sudo sysctl vm.swappiness=10"
echo "  To persist: echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf"

