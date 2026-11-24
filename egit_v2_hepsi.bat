@echo off
chcp 65001 > nul
title MediVision AI - v2 Model Egitimleri
cd /d "%~dp0"
echo ======================================================================
echo   v2 rapor modeli egitimleri (12 adet, sirayla)
echo   - Her egitim en iyi epoch'u otomatik olarak best.pth'ye kaydeder
echo   - Tamamlanmis egitimler atlanir, yarida kalanlar kaldigi yerden devam eder
echo   - Durdurmak icin: Ctrl + C  (sonra ayni dosyayi tekrar calistirin)
echo ======================================================================
echo.

for %%M in (d121_tr yolo_d121_tr d121chex_tr yolo_d121chex_tr r101_tr yolo_r101_tr swint_tr yolo_swint_tr vgg19_tr yolo_vgg19_tr unet34_tr yolo_unet34_tr) do (
    echo.
    echo ------------------------------------------------------------------
    echo   Model: %%M
    echo ------------------------------------------------------------------
    .\medikal_env\Scripts\python.exe train_rapor_modeli_v2.py --model %%M
    if errorlevel 1 (
        echo [!] %%M egitiminde hata olustu. Kalan egitimler durduruldu.
        pause
        exit /b 1
    )
)

echo.
echo Tum egitimler tamamlandi. Test setinde olcmek icin:
echo   .\medikal_env\Scripts\python.exe degerlendir_rapor_modelleri.py
pause
