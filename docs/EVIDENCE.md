# Evidence exports

Timing CSV values, input/model/engine hashes and numerical results are retained. Absolute source paths in legacy reports were converted to project-relative paths. Compressed artifacts use deterministic gzip headers. Original run source hashes remain historical records; the release-source validation records the cleaned implementation's current hashes.

Ordinary code comments and redundant module descriptions were removed without changing numerical operations. The release source passed CPU, Metal and RTX 5080 checks. The initial contended timing diagnostic was collected before this cleanup. Full contended baseline and graph repeats use the cleaned source. New decoder experiments record harness, decoder module and CUDA kernel hashes. The final-gather reports match the current implementation; the earlier candidate and offset runs retain the source hashes of those earlier variants. None of these timing runs is a clean performance result.

Hostnames, command paths, device UUIDs, private connection details, raw execution logs, package-location dumps, weights and engines are excluded from the release snapshot. Required third-party copyright notices are retained.

Run the privacy checker on source and Git history before publishing new evidence:

```bash
python tools/check_release.py . --git-history
```

Use `--deny-pattern` for additional organization-specific identifiers. Matching values are not printed. A passed pattern scan is a check of the configured patterns, not a guarantee that arbitrary future data is anonymous.

The tested CUDA source stages are preserved in Git history:

| Evidence pair | Source revision |
| --- | --- |
| `fused-contended` and repeat | `cb0550b` |
| `offset-contended` and repeat | `d01b393` |
| `finish-contended` and repeat | Current tracked harness, module and CUDA kernel; hashes match reports |

The `candidate-values.json` report additionally checks every fused intermediate on all six saved TensorRT outputs. Profiling reports are labelled `contended_profile`; their intrusive stage waits and operator tracing are separate from the matched benchmark samples.
