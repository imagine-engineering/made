param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Installer,
    [Parameter(Mandatory = $true)][string]$Editor,
    [Parameter(Mandatory = $true)][string]$ProductName,
    [Parameter(Mandatory = $true)][string]$Version
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing.Common

$editorMetadata = [System.Diagnostics.FileVersionInfo]::GetVersionInfo($Editor)
if ($editorMetadata.ProductName -cne $ProductName -or $editorMetadata.FileVersion -cne $Version) {
    throw "Installed editor version resources do not match the product and release version"
}

foreach ($executable in @($Installer, $Editor)) {
    $embedded = [System.Drawing.Icon]::ExtractAssociatedIcon($executable)
    if ($null -eq $embedded) {
        throw "No icon was found in $executable"
    }
    $expected = $null
    $expectedBitmap = $null
    $embeddedBitmap = $null
    try {
        $expected = [System.Drawing.Icon]::new($Source, $embedded.Size)
        $expectedBitmap = $expected.ToBitmap()
        $embeddedBitmap = $embedded.ToBitmap()
        if ($expectedBitmap.Size -ne $embeddedBitmap.Size) {
            throw "Icon size differs in $executable"
        }
        for ($row = 0; $row -lt $embeddedBitmap.Height; $row++) {
            for ($column = 0; $column -lt $embeddedBitmap.Width; $column++) {
                $actualPixel = $embeddedBitmap.GetPixel($column, $row)
                $expectedPixel = $expectedBitmap.GetPixel($column, $row)
                if ($actualPixel.A -eq 0 -and $expectedPixel.A -eq 0) {
                    continue
                }
                if ($actualPixel.ToArgb() -ne $expectedPixel.ToArgb()) {
                    throw "Product icon pixels differ in $executable"
                }
            }
        }
        Write-Output "Verified product icon in $executable"
    }
    finally {
        if ($null -ne $embeddedBitmap) { $embeddedBitmap.Dispose() }
        if ($null -ne $expectedBitmap) { $expectedBitmap.Dispose() }
        if ($null -ne $expected) { $expected.Dispose() }
        $embedded.Dispose()
    }
}
