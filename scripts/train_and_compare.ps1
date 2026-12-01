# Обучить нейросеть тем Миры и сравнить со старой — одной командой (Windows, после bootstrap_lenovo.ps1).
# Скачивает основную модель с GitHub, если её нет, обучает с заданным seed, гоняет закрытые тесты
# и собирает архив результатов. Рабочую модель runs\mira_intent НЕ заменяет.
#   ПК с RTX 5060:  powershell -ExecutionPolicy Bypass -File scripts\train_and_compare.ps1 -Seed 7  -Tag pc5060
#   Ноутбук:        powershell -ExecutionPolicy Bypass -File scripts\train_and_compare.ps1 -Seed 11 -Tag laptop
param([int]$Seed = 7, [string]$Tag = "pc", [int]$Epochs = 40, [int]$BatchSize = 64)
$ErrorActionPreference = "Continue"   # предупреждения в stderr не должны обрывать обучение; ошибки ловим по $LASTEXITCODE
$root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $root
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONPATH = "$root"
$env:PYTHONIOENCODING = "utf-8"
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "Нет .venv: сначала scripts\bootstrap_lenovo.ps1 -Cuda cu128" -ForegroundColor Red; exit 1 }
$name = "mira_intent_${Tag}_seed$Seed"
$out = "runs\$name"
$log = "runs\$name.log"
New-Item -ItemType Directory -Force -Path $out | Out-Null

Write-Host "1/5 Видеокарта" -ForegroundColor Cyan
& $py -c "import torch; print('torch', torch.__version__); print('GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'НЕТ — обучение пойдёт на процессоре, это очень долго')" | Tee-Object -FilePath $log

Write-Host "2/5 Основная модель" -ForegroundColor Cyan
& $py scripts\fetch_base_model.py
if ($LASTEXITCODE -ne 0) { exit 1 }

Write-Host "3/5 Обучение (seed $Seed, $Epochs эпох)" -ForegroundColor Cyan
$t0 = Get-Date
& $py -m mira.train_intent --checkpoint runs\main\dialogue\best.pt --tokenizer artifacts\tokenizer.json --epochs $Epochs --seed $Seed `
    --batch-size $BatchSize --bank config\bank.json --extra-train data\delivery_v2\intent\train.jsonl `
    --val-file data\delivery_v2\intent\val.jsonl --out "$out\intent.pt" 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -ne 0) { Write-Host "Обучение не прошло (если CUDA out of memory — добавьте -BatchSize 32)" -ForegroundColor Red; exit 1 }
$minutes = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
"Время обучения: $minutes мин" | Tee-Object -FilePath $log -Append

Write-Host "4/5 Закрытые тесты: старая модель и новая" -ForegroundColor Cyan
foreach ($t in @(@("indep", "data/blind_gen/final_indep_rounds.txt"), @("blind", "data/blind_gen/rounds.txt"))) {
    "== $($t[0]): старая" | Tee-Object -FilePath $log -Append
    & $py -m mira.blind_run --rounds $t[1] --out "$out\$($t[0])_old.json" | Tee-Object -FilePath $log -Append
    "== $($t[0]): новая" | Tee-Object -FilePath $log -Append
    & $py -m mira.blind_run --rounds $t[1] --intent "$out\intent.pt" --out "$out\$($t[0])_new.json" | Tee-Object -FilePath $log -Append
}
& $py -m mira.eval_candidate --name "current" --config-dir config --intent runs\mira_intent\intent.pt --out-dir $out | Out-Null
& $py -m mira.eval_candidate --name "new" --config-dir config --intent "$out\intent.pt" --out-dir $out | Out-Null
& $py -m mira.eval_candidate --compare "$out\current.json" "$out\new.json" --out-dir $out 2>&1 | Tee-Object -FilePath $log -Append

Write-Host "5/5 Архив" -ForegroundColor Cyan
Copy-Item $log $out -Force
$zip = Join-Path (Split-Path -Parent $root) "$name.zip"
Compress-Archive -Force -Path $out -DestinationPath $zip
Write-Host "Готово. Отправьте команде файл: $zip" -ForegroundColor Green
