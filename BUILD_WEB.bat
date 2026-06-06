@echo off
echo ============================================
echo   REA Monitor — Build Web (Flutter Web)
echo ============================================
echo.

cd /d "%~dp0"

echo [1/2] Recuperation des dependances...
flutter pub get
if %errorlevel% neq 0 (
    echo ERREUR: flutter pub get a echoue
    pause
    exit /b 1
)

echo.
echo [2/2] Build Web Release...
flutter build web --release --web-renderer canvaskit
if %errorlevel% neq 0 (
    echo ERREUR: Build Web a echoue
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Build Web genere avec succes !
echo ============================================
echo.
echo Dossier de sortie: build\web\
echo.
echo Options de deploiement:
echo.
echo   1. NETLIFY (gratuit):
echo      - Allez sur app.netlify.com
echo      - Glissez le dossier build\web\
echo      - URL publique generee automatiquement
echo.
echo   2. GITHUB PAGES (gratuit):
echo      - git subtree push --prefix build/web origin gh-pages
echo.
echo   3. Serveur local (test):
echo      cd build\web ^&^& python -m http.server 8080
echo      Ouvrir: http://localhost:8080
echo.

explorer build\web\
pause
