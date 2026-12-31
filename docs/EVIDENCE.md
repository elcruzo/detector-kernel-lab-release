# Evidence exports

Timing CSV values, input/model/engine hashes and numerical results are retained. Absolute source paths in legacy reports were converted to project-relative paths. Compressed artifacts use deterministic gzip headers. Original run source hashes remain historical records; the release-source validation records the cleaned implementation's current hashes.

Ordinary code comments and redundant module descriptions were removed without changing numerical operations. The release source passed CPU, Metal and RTX 5080 checks. The initial contended timing diagnostic was collected before this cleanup. Full contended baseline and graph repeats use the cleaned source. New decoder experiments record both harness and decoder hashes. None of these timing runs is a clean performance result.

Hostnames, command paths, device UUIDs, private connection details, raw execution logs, package-location dumps, weights and engines are excluded from the release snapshot. Required third-party copyright notices are retained.

Run the privacy checker on source and Git history before publishing new evidence:

```bash
python tools/check_release.py . --git-history
```

Use `--deny-pattern` for additional organization-specific identifiers. Matching values are not printed. A passed pattern scan is a check of the configured patterns, not a guarantee that arbitrary future data is anonymous.
