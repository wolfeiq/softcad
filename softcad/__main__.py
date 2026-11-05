"""Serve the built workbench and its API on one local port."""
import argparse
from pathlib import Path

import uvicorn
from starlette.staticfiles import StaticFiles

from .api.app import app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=5173)
    parser.add_argument('--ui-dir', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'frontend' / 'dist')
    args = parser.parse_args()
    if not (args.ui_dir / 'index.html').is_file():
        parser.error('Build the interface first: cd frontend && npm ci && npm run build')
    app.mount('/', StaticFiles(directory=args.ui_dir, html=True), name='workbench')
    uvicorn.run(app, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
