$siteRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$previewUrl = 'http://127.0.0.1:4173/'

try {
    $response = Invoke-WebRequest -Uri $previewUrl -UseBasicParsing -TimeoutSec 2
    if ($response.StatusCode -eq 200) {
        Write-Output "Preview is already running at $previewUrl"
        return
    }
} catch {
    # Start the preview below.
}

$pythonExe = (Get-Command python -ErrorAction Stop).Source
$siteOutput = Join-Path $siteRoot 'dist'
Start-Process -FilePath $pythonExe -ArgumentList @('-m', 'http.server', '4173', '--bind', '127.0.0.1', '--directory', $siteOutput) -WorkingDirectory $siteRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $siteRoot 'preview.out.log') -RedirectStandardError (Join-Path $siteRoot 'preview.err.log')

for ($attempt = 0; $attempt -lt 20; $attempt++) {
    Start-Sleep -Milliseconds 250
    try {
        $response = Invoke-WebRequest -Uri $previewUrl -UseBasicParsing -TimeoutSec 2
        if ($response.StatusCode -eq 200) {
            Write-Output "Preview is running at $previewUrl"
            return
        }
    } catch {
        # Wait for Python to bind the port.
    }
}

throw "Preview did not start. Check preview.err.log in $siteRoot"
