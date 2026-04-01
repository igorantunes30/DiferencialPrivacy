#!/usr/bin/env python
"""
TensorBoard Launcher for PFLlib-DP

Usage:
    python start_tensorboard.py [--port PORT] [--logdir LOGDIR]

This script starts TensorBoard server for visualizing federated learning experiments.
"""

import argparse
import subprocess
import sys
import os
import webbrowser
import time


def main():
    parser = argparse.ArgumentParser(description='Start TensorBoard for PFLlib-DP')
    parser.add_argument('--port', type=int, default=6006,
                        help='Port to run TensorBoard (default: 6006)')
    parser.add_argument('--logdir', type=str, default='./runs',
                        help='Log directory (default: ./runs)')
    parser.add_argument('--host', type=str, default='localhost',
                        help='Host address (default: localhost)')
    parser.add_argument('--no-browser', action='store_true',
                        help='Do not open browser automatically')

    args = parser.parse_args()

    # Ensure log directory exists
    if not os.path.exists(args.logdir):
        os.makedirs(args.logdir)
        print(f"Created log directory: {args.logdir}")

    # Check if there are any runs
    runs = os.listdir(args.logdir) if os.path.exists(args.logdir) else []
    if runs:
        print(f"\nFound {len(runs)} experiment run(s):")
        for run in sorted(runs)[-5:]:  # Show last 5 runs
            print(f"  - {run}")
        if len(runs) > 5:
            print(f"  ... and {len(runs) - 5} more")
    else:
        print("\nNo experiment runs found yet.")
        print("Run an experiment with -tb True to generate logs.")

    url = f"http://{args.host}:{args.port}"
    print(f"\n{'='*60}")
    print(f"Starting TensorBoard...")
    print(f"Log directory: {os.path.abspath(args.logdir)}")
    print(f"URL: {url}")
    print(f"{'='*60}")
    print("\nPress Ctrl+C to stop TensorBoard\n")

    # Open browser after a short delay
    if not args.no_browser:
        def open_browser():
            time.sleep(2)
            webbrowser.open(url)

        import threading
        threading.Thread(target=open_browser, daemon=True).start()

    # Start TensorBoard
    try:
        subprocess.run([
            sys.executable, '-m', 'tensorboard.main',
            '--logdir', args.logdir,
            '--port', str(args.port),
            '--host', args.host,
            '--reload_interval', '5'  # Reload every 5 seconds for real-time updates
        ])
    except KeyboardInterrupt:
        print("\n\nTensorBoard stopped.")
    except FileNotFoundError:
        print("\nError: TensorBoard not found. Install it with:")
        print("  pip install tensorboard")
        sys.exit(1)


if __name__ == '__main__':
    main()
