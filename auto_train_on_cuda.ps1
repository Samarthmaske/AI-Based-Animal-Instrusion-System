# Automated overnight runner: waits for CUDA installation to complete, then trains YOLOv8 on GPU
$Host.UI.RawUI.WindowTitle = "Wildlife AI - 80 Animal YOLOv8 GPU Training"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Wildlife AI: Automated 80-Class Animal Training Pipeline" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host "Step 1: Waiting for CUDA PyTorch installation to finish..." -ForegroundColor Yellow

$maxWaitSeconds = 3600
$elapsed = 0

while ($elapsed -lt $maxWaitSeconds) {
    $cudaCheck = & .\.venv\Scripts\python.exe -c "import torch; print('CUDA_READY:' + str(torch.cuda.is_available()))" 2>&1
    if ($cudaCheck -match "CUDA_READY:True") {
        Write-Host "`n[SUCCESS] CUDA PyTorch is installed and active!" -ForegroundColor Green
        break
    }
    
    # Print heartbeat every 30 seconds
    if ($elapsed % 30 -eq 0) {
        Write-Host "Still downloading/installing CUDA PyTorch package (~2.4 GB)... (${elapsed}s elapsed)" -ForegroundColor DarkGray
    }
    
    Start-Sleep -Seconds 10
    $elapsed += 10
}

Write-Host "`nStep 2: Inspecting GPU Acceleration..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -c "import torch; print('  Device Name:', torch.cuda.get_device_name(0)); print('  VRAM:', round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2), 'GB')"

Write-Host "`nStep 3: Launching YOLOv8 Training (30 Epochs, Batch 8, Image Size 640)..." -ForegroundColor Green
Write-Host "Log will be streamed live and saved to: runs/train_overnight.log" -ForegroundColor Yellow

if (-not (Test-Path "runs")) { New-Item -ItemType Directory -Path "runs" | Out-Null }

& .\.venv\Scripts\python.exe train_80_animals.py --epochs 30 --batch 8 --imgsz 640 *>&1 | Tee-Object -FilePath "runs/train_overnight.log"

Write-Host "`n==========================================================" -ForegroundColor Green
Write-Host " ALL DONE! Model saved to models/animals80_best.pt" -ForegroundColor Green
Write-Host "==========================================================" -ForegroundColor Green
