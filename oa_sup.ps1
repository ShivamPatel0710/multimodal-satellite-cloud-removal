Write-Host "`n========== DRIVE SPACE ==========" -ForegroundColor Cyan

Get-PSDrive C |
Select-Object Name,
    @{Name="Used_GB";Expression={[math]::Round($_.Used / 1GB, 2)}},
    @{Name="Free_GB";Expression={[math]::Round($_.Free / 1GB, 2)}}

Write-Host "`n========== CURRENT PROCESSED DATA SIZE ==========" -ForegroundColor Cyan

$folder = "C:\Satellite_AI_Project\datasets\processed"

$bytes = (Get-ChildItem $folder -Recurse -File |
    Measure-Object -Property Length -Sum).Sum

Write-Host "Processed data size: $([math]::Round($bytes / 1GB, 2)) GB"