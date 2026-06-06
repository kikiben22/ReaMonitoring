@echo off
echo ============================================
echo   REA Monitor — Build APK Android
echo ============================================
echo.

cd /d "%~dp0"

echo [1/3] Recuperation des dependances...
flutter pub get
if %errorlevel% neq 0 (
    echo ERREUR: flutter pub get a echoue
    pause
    exit /b 1
)

echo.
echo [2/3] Generation des icones...
dart run flutter_launcher_icons
if %errorlevel% neq 0 (
    echo ATTENTION: Generation icones echouee (non bloquant)
)

echo.
echo [3/3] Build APK Release...
flutter build apk --release --split-per-abi
if %errorlevel% neq 0 (
    echo ERREUR: Build APK a echoue
    pause
    exit /b 1
)

echo.
echo ============================================
echo   APK genere avec succes !
echo ============================================
echo.
echo Fichiers APK disponibles dans:
echo   build\app\outputs\flutter-apk\
echo.
echo   - app-arm64-v8a-release.apk   (Android recent - recommande)
echo   - app-armeabi-v7a-release.apk (Android ancien)
echo   - app-x86_64-release.apk      (Emulateur)
echo.
echo Pour partager: envoyez app-arm64-v8a-release.apk
echo               via WhatsApp, email, ou clé USB
echo.

explorer build\app\outputs\flutter-apk\
pause
