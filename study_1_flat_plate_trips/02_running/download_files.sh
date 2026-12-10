#!/bin/bash

# Check arguments
if [ -z "$1" ]; then
  echo "Usage: $0 <remote_case_directory> <destination_directory>"
  exit 1
fi

REMOTE_LOC="$1"
DEST_DIR=$REMOTE_LOC

# Default destination to current dir if not provided
if [ -z "$DEST_DIR" ]; then
  DEST_DIR="."
fi

# Remote server and base path
# Set REMOTE_SERVER to your ssh host alias and REMOTE_ROOT to the project directory on the cluster
REMOTE_SERVER="${REMOTE_SERVER:-isambard3}"
REMOTE_ROOT="${REMOTE_ROOT:-/projects/YOUR_PROJECT}"
REMOTE_DIR="$REMOTE_ROOT/$REMOTE_LOC"

# Ensure destination exists
mkdir -p "$DEST_DIR"

# File patterns to download
PATTERNS=("mean2*" "mnod2*" "ucu2*" "und2*")

echo "Connecting to $REMOTE_SERVER to check for files..."

for pattern in "${PATTERNS[@]}"; do
  echo "Checking files matching pattern '$pattern'..."

  # Get list of matching remote files
  FILES=$(ssh "$REMOTE_SERVER" "cd '$REMOTE_DIR' && ls $pattern 2>/dev/null")
  
  for file in $FILES; do
    if [ -f "$DEST_DIR/$file" ]; then
      echo "Skipping existing file: $file"
    else
      echo "Downloading: $file"
      scp "$REMOTE_SERVER:$REMOTE_DIR/$file" "$DEST_DIR"
    fi
  done
done

# Download .txt files
scp "$REMOTE_SERVER:$REMOTE_DIR/*.txt" "$DEST_DIR"

# Download lr* files
scp "$REMOTE_SERVER:$REMOTE_DIR/lr*" "$DEST_DIR"

# Download probe_* files
scp "$REMOTE_SERVER:$REMOTE_DIR/probe_*" "$DEST_DIR"

echo "Download complete!"

