"""Génère les icônes PWA pour REA Monitor"""
import os, struct, zlib

os.makedirs("public/icons", exist_ok=True)

def make_png(size, bg=(0,13,26), fg=(0,191,255)):
    """Génère un PNG carré avec logo REA Monitor"""
    import math
    img = []
    cx = cy = size // 2
    r = size * 0.38

    for y in range(size):
        row = []
        for x in range(size):
            # Fond arrondi
            dx, dy = x - cx, y - cy
            dist = math.sqrt(dx*dx + dy*dy)
            corner = size * 0.18

            # Pixel dans le fond arrondi ?
            in_bg = (abs(dx) < cx - corner or abs(dy) < cy - corner or
                     math.sqrt((abs(dx)-(cx-corner))**2 + (abs(dy)-(cy-corner))**2) < corner)

            if not in_bg:
                row.extend([0, 0, 0, 0])  # transparent
            else:
                # Croix médicale
                in_cross = (abs(dx) < size*0.08 or abs(dy) < size*0.08) and dist < r*0.95
                # Coeur battement (ECG simplifié)
                ecg_y = cy + size*0.18
                in_ecg = False
                if abs(y - ecg_y) < size*0.02 and abs(dx) < size*0.35:
                    in_ecg = True
                if abs(dx) < size*0.04 and abs(y - cy) < size*0.06:
                    in_ecg = True

                if in_cross or in_ecg:
                    row.extend([fg[0], fg[1], fg[2], 255])
                else:
                    row.extend([bg[0], bg[1], bg[2], 255])
        img.append(bytes(row))

    # PNG
    def chunk(name, data):
        c = zlib.crc32(name + data) & 0xffffffff
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', c)

    ihdr = struct.pack('>IIBBBBB', size, size, 8, 6, 0, 0, 0)
    idat_data = b''.join(b'\x00' + row for row in img)
    idat = zlib.compress(idat_data, 9)

    return (b'\x89PNG\r\n\x1a\n' +
            chunk(b'IHDR', ihdr) +
            chunk(b'IDAT', idat) +
            chunk(b'IEND', b''))

for size in [72, 96, 128, 192, 512]:
    png = make_png(size)
    path = f"public/icons/icon-{size}.png"
    with open(path, 'wb') as f:
        f.write(png)
    print(f"  [OK] {path} ({len(png)} bytes)")

print("Icones generees dans public/icons/")
