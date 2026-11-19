@echo off
chcp 65001 > nul
title MediVision AI - Klinik Karar Destek Sistemi
color 0b
echo ======================================================================
echo           MediVision AI - Klinik Karar Destek Sistemi (CDSS)
echo           YOLO Segmentasyon ^& VLM Doktor Raporlama Sunucusu
echo ======================================================================
echo.
echo [*] Derin ogrenme modelleri GPU/bellege yukleniyor (10-15 sn)...
echo [*] Lutfen bu siyah terminal penceresini KAPATMAYINIZ.
echo [*] Modeller yuklendiginde tarayiciniz (http://localhost:8000) otomatik acilacaktir!
echo.
cd /d "%~dp0"

.\medikal_env\Scripts\python.exe app.py

pause
