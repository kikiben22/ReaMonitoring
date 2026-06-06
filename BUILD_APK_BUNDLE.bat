@echo off
echo ============================================
echo   REA Monitor — Build AAB (Google Play Store)
echo ============================================
echo.

cd /d "%~dp0"

echo [1/2] Dependances...
flutter pub get

echo.
echo [2/2] Build App Bundle (AAB) pour Play Store...
flutter build appbundle --release
if %errorlevel% neq 0 (
    echo ERREUR: Build AAB a echoue
    pause
    exit /b 1
)

echo.
echo ============================================
echo   App Bundle genere !
echo ============================================
echo.
echo Fichier: build\app\outputs\bundle\release\app-release.aab
echo.
echo Ce fichier .aab est pour uploader sur Google Play Store.
echo Pour distribution directe, utilisez BUILD_ANDROID.bat (APK).
echo.

explorer build\app\outputs\bundle\release\
pause
