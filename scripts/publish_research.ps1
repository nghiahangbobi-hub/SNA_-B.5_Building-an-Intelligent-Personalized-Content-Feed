# Run from your signed-in Windows terminal to publish the prepared research handoff.
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$gitArgs = @('-c', ('safe.directory=' + $repoRoot.Replace('\', '/')), '-C', $repoRoot)
$expectedRemote = 'https://github.com/nghiahangbobi-hub/SNA_-B.5_Building-an-Intelligent-Personalized-Content-Feed.git'
$branch = & git @gitArgs branch --show-current
if ($LASTEXITCODE -ne 0 -or $branch -ne 'feat/thg-rec') { throw 'Expected branch feat/thg-rec; inspect your checkout first.' }
$remote = & git @gitArgs remote get-url origin
if ($LASTEXITCODE -ne 0 -or $remote -ne $expectedRemote) { throw 'Unexpected origin; inspect your remote first.' }
$paths = @(
    '.gitattributes', '.gitignore', 'README.md',
    'configs/c01_mvp.yaml', 'configs/c02_node.yaml', 'configs/g5_reference.yaml',
    'configs/l01_qwen.yaml', 'configs/minilm_g5_reference.json', 'configs/research_inputs.json',
    'docs/experiments/research_extensions.md', 'docs/archive/research_3day_status.md', 'docs/research_3day_preflight.json',
    'requirements-llm.txt', 'scripts/run_thg_rec.py', 'scripts/build_research_handoff.py',
    'scripts/cache_llm_embeddings.py', 'scripts/freeze_research_plan.py',
    'scripts/research_notebook.py', 'scripts/run_research.py', 'scripts/summarize_research.py',
    'scripts/publish_research.ps1', 'src/models/thg_rec.py', 'src/models/checkpoints.py',
    'src/models/fusion_context.py', 'src/models/llm_cache.py', 'src/models/run_provenance.py',
    'tests/test_research_extensions.py',
    'notebooks/research_3day/hoang_seed0.ipynb', 'notebooks/research_3day/phuc_seed1.ipynb',
    'notebooks/research_3day/nhiem_seed2.ipynb', 'notebooks/research_3day/nhiem_cache_llm.ipynb',
    'notebooks/research_3day/handoff_manifest.json'
)
$staged = @(& git @gitArgs diff --cached --name-only)
if ($LASTEXITCODE -ne 0) { throw 'Could not inspect staged files.' }
if (@($staged | Where-Object { $_ -notin $paths }).Count -gt 0) {
    throw 'Other work is already staged. Keep it separate before publishing this handoff.'
}
foreach ($path in $paths) {
    if (-not (Test-Path -LiteralPath (Join-Path $repoRoot $path) -PathType Leaf)) { throw ('Missing file: ' + $path) }
}
& git @gitArgs add -- @paths
if ($LASTEXITCODE -ne 0) { throw 'Could not stage the research handoff.' }
& git @gitArgs diff --cached --quiet
$changes = $LASTEXITCODE
if ($changes -gt 1) { throw 'Could not inspect staged changes.' }
if ($changes -eq 1) {
    & git @gitArgs commit -m 'Add C01 C02 and frozen LLM three-day research handoff'
    if ($LASTEXITCODE -ne 0) { throw 'Commit failed. Fix the reported Git configuration, then rerun.' }
}
& git @gitArgs push origin feat/thg-rec
if ($LASTEXITCODE -ne 0) { throw 'Push failed. Check network and GitHub sign-in; the local commit is preserved.' }
Write-Output 'Published. Teammates can pull origin feat/thg-rec and open docs/experiments/research_extensions.md.'
