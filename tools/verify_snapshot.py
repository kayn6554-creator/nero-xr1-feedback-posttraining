#!/usr/bin/env python3
"""Offline read-only syntax and hash validation; no torch or training."""
import ast, hashlib, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
errors=[]
for base in ('xr1-posttrain','inference-reference','data-preparation','experiments/phase21-prefix'):
    for p in (root/base).rglob('*.py'):
        try: ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
        except Exception as e: errors.append(str(p.relative_to(root))+': '+str(e))
for line in (root/'evidence/snapshot-sha256.txt').read_text().splitlines():
    digest,name=line.split('  ',1)
    p=root/name
    if not p.is_file():
        errors.append('missing historical snapshot file: '+name)
    elif hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
        errors.append('differs from historical snapshot hash: '+name)
print('PASS: source syntax and hashes' if not errors else '\n'.join(errors))
sys.exit(bool(errors))
