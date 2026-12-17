$root = "C:\Satellite_AI_Project"

Get-ChildItem $root -Recurse -File |
Where-Object {
    $_.Extension -match '\.(csv|json|xml|txt|shp|gpkg)$' -or
    $_.Name -match 'mask|metadata|readme'
} |
Select-Object FullName, Length