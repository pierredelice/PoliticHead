- [x] Inspect existing downloader and model wiring.
- [x] Extend comparison-model downloader.
- [x] Add SLURM training entry point for comparison models.
- [x] Wire comparison models into evaluation scripts.
- [x] Verify script syntax and path consistency.

## Review

Downloaded Mistral, Salamandra, and Teuken into the Grace models directory.
EuroLLM requires a Hugging Face token/terms acceptance and was skipped.
Shell syntax checks, Python compile checks, and whitespace checks passed.
Runtime tokenizer import checks were not conclusive in the sandbox because
transformers import hung; static config checks confirmed Mistral/Salamandra
have native chat templates and Teuken needs the fallback template.
