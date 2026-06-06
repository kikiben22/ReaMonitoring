"""
Serveur APK REA Monitor — Partage public via ngrok
Accessible depuis n'importe quel reseau (pas seulement le WiFi local).

Usage :
    python serve_apk.py           <- WiFi local seulement
    python serve_apk.py --public  <- URL publique via ngrok (internet)
"""

import http.server, threading, socket, os, sys, subprocess, time, json
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
APK_FOLDER = Path(r'C:\Users\DELL\rea\mobile_flutter\build\app\outputs\flutter-apk')
APK_FILE   = 'app-release.apk'
PUBLIC_FLAG = '--public' in sys.argv

# ── IP locale ─────────────────────────────────────────────────────────────────
def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(('8.8.8.8', 80))
    ip = s.getsockname()[0]
    s.close()
    return ip

# ── Choisir un port libre ─────────────────────────────────────────────────────
def find_port():
    for p in [9000, 9001, 9090, 8888, 7777]:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.bind(('0.0.0.0', p))
            s.close()
            return p
        except OSError:
            continue
    return 9000

# ── Serveur HTTP simple ───────────────────────────────────────────────────────
class APKHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f'  [TELECHARGEMENT] {self.address_string()} -> {args[0]}')

    def do_GET(self):
        if self.path == '/' or self.path == '':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(f'''<!DOCTYPE html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>REA Monitor — Telecharger</title>
<style>
  body{{background:#0a0e1a;color:#fff;font-family:Arial;text-align:center;padding:40px 20px}}
  h1{{color:#00bfff;font-size:28px;margin-bottom:10px}}
  p{{color:#8a9bbf;margin-bottom:30px}}
  a.btn{{background:#0066ff;color:#fff;padding:18px 36px;border-radius:12px;
          text-decoration:none;font-size:20px;display:inline-block;margin:10px}}
  .note{{font-size:13px;color:#666;margin-top:20px}}
</style></head>
<body>
  <h1>REA Monitor</h1>
  <p>Application Mobile ICU — Android</p>
  <a href="/{APK_FILE}" class="btn">TELECHARGER APK</a>
  <div class="note">Activez "Sources inconnues" dans Parametres Android avant installation</div>
</body></html>'''.encode('utf-8'))
        else:
            super().do_GET()

# ── ngrok pour URL publique ───────────────────────────────────────────────────
def start_ngrok(port):
    """Lance ngrok et retourne l'URL publique."""
    try:
        # Verifier si ngrok est installe
        result = subprocess.run(['ngrok', 'version'], capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print('\n  [!] ngrok non installe.')
        print('      Installez ngrok : https://ngrok.com/download')
        print('      Puis : ngrok config add-authtoken VOTRE_TOKEN')
        return None

    # Lancer ngrok en arriere-plan
    proc = subprocess.Popen(
        ['ngrok', 'http', str(port), '--log=stdout'],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    time.sleep(2.5)  # laisser ngrok demarrer

    # Recuperer l URL via l API locale de ngrok
    try:
        import urllib.request
        with urllib.request.urlopen('http://localhost:4040/api/tunnels', timeout=3) as resp:
            data = json.loads(resp.read())
            tunnels = data.get('tunnels', [])
            for t in tunnels:
                if t.get('proto') == 'https':
                    return t['public_url']
            if tunnels:
                return tunnels[0]['public_url']
    except Exception:
        pass
    return None

# ── QR Code terminal ──────────────────────────────────────────────────────────
def print_qr(url):
    try:
        import qrcode
    except ImportError:
        os.system('pip install qrcode -q')
        import qrcode

    qr = qrcode.QRCode(border=2)
    qr.add_data(url)
    qr.make()
    qr.print_ascii(invert=True)

# ── Sauvegarder l URL pour le frontend ───────────────────────────────────────
def save_url(url):
    """Sauvegarde l'URL APK pour que le frontend puisse la lire."""
    config_file = Path(r'C:\Users\DELL\rea\backend\apk_url.json')
    config_file.write_text(json.dumps({'url': url, 'ts': time.time()}), encoding='utf-8')

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    if not APK_FOLDER.exists():
        print(f'[ERREUR] Dossier APK introuvable: {APK_FOLDER}')
        print('         Lancez d abord: BUILD_APK.bat')
        input('\nAppuyez ENTREE pour quitter...')
        return

    os.chdir(APK_FOLDER)
    local_ip = get_local_ip()
    port     = find_port()

    # Demarrer le serveur HTTP
    server = http.server.HTTPServer(('0.0.0.0', port), APKHandler)
    t = threading.Thread(target=server.serve_forever)
    t.daemon = True
    t.start()

    local_url = f'http://{local_ip}:{port}/{APK_FILE}'

    print('\n' + '='*55)
    print('   REA Monitor — Serveur APK')
    print('='*55)

    # Tenter ngrok si --public
    public_url = None
    if PUBLIC_FLAG:
        print('\n  Connexion ngrok en cours...')
        public_url = start_ngrok(port)

    if public_url:
        dl_url = f'{public_url}/{APK_FILE}'
        print(f'\n  URL PUBLIQUE (internet) :')
        print(f'  {dl_url}')
        print(f'\n  URL WiFi local :')
        print(f'  {local_url}')
        save_url(dl_url)
        qr_url = dl_url
    else:
        if PUBLIC_FLAG:
            print('  Acces public indisponible -> mode WiFi local')
        print(f'\n  URL WiFi local :')
        print(f'  {local_url}')
        save_url(local_url)
        qr_url = local_url

    print('\n  QR CODE (scannez avec votre telephone) :')
    print()
    print_qr(qr_url)

    print('='*55)
    print('  Serveur actif. Appuyez ENTREE pour arreter.')
    print('='*55 + '\n')
    input()
    server.shutdown()

if __name__ == '__main__':
    main()
