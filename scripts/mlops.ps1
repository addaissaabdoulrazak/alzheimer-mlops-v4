param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Test', 'TestPrive', 'Synthetique', 'Experimental', 'Importer', 'Preparer')]
    [string]$Action,
    [string]$Out,
    [string]$TrackingUri = 'http://127.0.0.1:5000'
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    if (Test-Path '.venv-mlops/Scripts/python.exe') {
        $python = '.venv-mlops/Scripts/python.exe'
    } elseif (Test-Path '.venv/Scripts/python.exe') {
        $python = '.venv/Scripts/python.exe'
    } else {
        $python = 'python'
    }
    switch ($Action) {
        Test { & $python -m pytest -q tests/mlops alzheimer_gnn/tests -m 'not private' }
        TestPrive { & $python -m pytest -q tests/mlops alzheimer_gnn/tests }
        Preparer { & $python -m mlops.stage }
        Importer { & $python -m mlops.pipeline --mode import-historique --tracking-uri $TrackingUri }
        default {
            if (-not $Out) {
                $Out = Join-Path 'mlops-runtime' ($Action.ToLower() + '-' + [Guid]::NewGuid().ToString('N'))
            }
            & $python -m mlops.pipeline --mode $Action.ToLower() --out $Out --tracking-uri $TrackingUri
        }
    }
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
