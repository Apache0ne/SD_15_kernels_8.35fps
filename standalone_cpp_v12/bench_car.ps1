[CmdletBinding()]
param([ValidateSet(4,6,8,16)][int]$Producers=8,
      [switch]$Wide64,
      
    [switch]$Compare,
    [switch]$Suite,
    [switch]$CompareImplicit,
    [switch]$Test6,
    [switch]$Test7,
    [ValidateSet(0,128,160,320)][int]$ImplicitTile=0,
    [ValidateRange(1,7)][int]$ImplicitWidths=1,
    [ValidateRange(1,3)][int]$ImplicitConvs=3,
    [ValidateRange(1,7)][int]$GuidedSteps=2,
    [ValidateRange(1,100)][int]$Repeat=9,
    [ValidateRange(1,10)][int]$Rounds=1,
    [ValidateRange(0,2)][int]$PackPlan=0,
    [switch]$NoShare,
    [switch]$Build
)
$ErrorActionPreference='Stop'
if(($Test6 -and $Test7) -or (($Test6 -or $Test7) -and $ImplicitTile)){throw 'Choose only one of -Test6, -Test7 or -ImplicitTile'}
$selector=if($Test7){7}elseif($Test6){6}else{$ImplicitTile}
if($CompareImplicit -and ($Compare -or !$selector)){throw 'Use -CompareImplicit with -Test6, -Test7 or -ImplicitTile and omit -Compare'}
$control=if($CompareImplicit){'packed'}else{'v11'}
$paired=$Compare -or $CompareImplicit
Push-Location $PSScriptRoot
$settings=@{HYPER_DWD_FP8='1';HYPER_SPARGE_S1='1';HYPER_SPARGE_TAU='6';HYPER_SPARGE_SIM='0.55';
    HYPER_CFG_CACHE='1';HYPER_CFG_STEPS="$GuidedSteps";HYPER_TOME='0';HYPER_TOME_LATE='0';
    HYPER_TOME_LATE_STEPS='0';HYPER_SHARE_PREFIX=$(if($NoShare){'0'}else{'1'});
    HYPER_IMPLICIT="$selector";HYPER_TEST7_WIDE64="$([int]$Wide64.IsPresent)"; HYPER_IMPLICIT_PRODUCERS="$Producers"; HYPER_IMPLICIT_WIDTHS="$ImplicitWidths";HYPER_IMPLICIT_CONVS="$ImplicitConvs";
    HYPER_PACK_PLAN="$PackPlan";HYPER_RETUNE='0';HYPER_NO_CACHE='0'}
$prior=@{}
try {
    foreach ($key in $settings.Keys) {
        $prior[$key]=[Environment]::GetEnvironmentVariable($key)
        [Environment]::SetEnvironmentVariable($key,$settings[$key])
    }
    if ($Build -or !(Test-Path .\hyper_sm120.exe)) { & .\build_exe.ps1 }
    if ($Test6 -or $Test7) {
        $exeTime=(Get-Item .\hyper_sm120.exe).LastWriteTimeUtc
        foreach($file in 'include\hyper_implicit.h','src\hyper_implicit.cu','src\hyper_unet_graph.cu'){
            if((Get-Item $file).LastWriteTimeUtc -gt $exeTime){throw 'Rebuild V12 with -Build before running this test'}
        }
        $threads=if($Test7){($Producers+10)*32}else{320}
        $shape=if($Test7 -and $Wide64){"spatial Wide64 M32/N320 M16/N640"}elseif($Test7){"spatial M64/N160 M32/N320 M16/N640"}else{"M64 N160"}
        Write-Host "Test ${selector}: $shape K256, $threads threads, width mask $ImplicitWidths, convolution mask $ImplicitConvs"
    }
    $cases=@(
        @{id='car';seed=42;prompt='A red vintage car parked in the desert at sunset'},
        @{id='portrait';seed=7003;prompt='Closeup portrait of a woman with freckles and curly hair, soft window lighting, detailed photograph'},
        @{id='forest';seed=1103;prompt='A mountain lake surrounded by pine forest, autumn foliage, detailed reflections, landscape photograph'},
        @{id='fabric';seed=99;prompt='Macro photograph of embroidered flowers on a woven blue scarf, intricate stitching, natural light'},
        @{id='street';seed=501;prompt='Tokyo street at night in the rain, neon signs, storefronts, pedestrians, wet pavement'},
        @{id='type';seed=171;prompt='Vintage poster of a mountain, large bold typography reading SUMMIT, red and cream ink'}
    )
    if(!$Suite){$cases=@($cases[0])}
    $dir="output\bench_$(Get-Date -Format yyyyMMdd_HHmmss_fff)"
    New-Item -ItemType Directory $dir | Out-Null
    $settings | ConvertTo-Json | Set-Content "$dir\settings.json"
    $stats=@()
    for($round=1;$round -le $Rounds;$round++){
        $index=0
        foreach($case in $cases){
            $order=@('v12')
            if($paired){$order=if(($round+$index)%2){@($control,'v12')}else{@('v12',$control)}}
            $index++
            $hashes=@{}
            foreach($version in $order){
                $env:HYPER_IMPLICIT=if($version -eq 'v12'){"$selector"}else{'0'}
                $exe=if($version -eq 'v11'){'..\standalone_cpp_v11\hyper_sm120.exe'}else{'.\hyper_sm120.exe'}
                $base="$dir\$($case.id)_${round}_$version"
                $result=& $exe --root .. --prompt $case.prompt --seed $case.seed --mode exact --steps 8 --width 512 --height 512 --guidance 2.0 --warmup 2 --repeat $Repeat --output "$base.png"
                if($LASTEXITCODE){throw "$exe failed ($LASTEXITCODE)"}
                $result | Set-Content "$base.log"
                if(($result -join ' ') -notmatch 'wall_to_rgb: min=[0-9.]+ med=([0-9.]+)'){throw 'Missing benchmark summary'}
                $ms=[double]::Parse($Matches[1],[Globalization.CultureInfo]::InvariantCulture)
                $hashes[$version]=(Get-FileHash -LiteralPath "$base.png").Hash
                $record=[pscustomobject]@{round=$round;case=$case.id;seed=$case.seed;version=$version;tile=$env:HYPER_IMPLICIT;wide64=($Wide64.IsPresent -and $version -eq "v12");producers=$(if($env:HYPER_IMPLICIT -eq "7"){$Producers}else{0});ms=$ms;fps=[math]::Round(1000/$ms,3);hash=$hashes[$version];prompt=$case.prompt}
                $record | Export-Csv "$dir\results.csv" -NoTypeInformation -Append
                $stats+=$record
                Write-Host "$version $($case.id) $ms ms $($record.fps) FPS"
            }
            if($paired -and ($hashes[$control] -ne $hashes.v12)){throw "Image mismatch for $($case.id) - inspect $dir"}
        }
    }
    if($paired){Write-Host "All $($cases.Count*$Rounds) $control/V12 image pairs are byte-identical."}
    foreach($group in ($stats | Group-Object version)){
        $times=@($group.Group.ms | Sort-Object)
        $median=($times[[int][math]::Floor(($times.Count-1)/2)]+$times[[int][math]::Floor($times.Count/2)])/2
        Write-Host "$($group.Name) median of run medians $median ms, $([math]::Round(1000/$median,3)) FPS"
    }
    Write-Host (Resolve-Path $dir).Path
} finally {
    foreach($key in $prior.Keys){[Environment]::SetEnvironmentVariable($key,$prior[$key])}
    Pop-Location
}
