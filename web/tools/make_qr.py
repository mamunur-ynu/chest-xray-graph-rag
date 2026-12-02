"""Tiny QR code maker (version 3-L, byte mode, no dependencies).

Usage:  python web/tools/make_qr.py "https://example.org/page"  > qr.svg
It is only meant for short URLs (up to 53 bytes), which is all the site needs.
"""
import sys

SIZE = 29            # version 3
DATA_CW, EC_CW = 55, 15


def rs_encode(data, n_ec):
    """Reed-Solomon parity bytes over GF(256), polynomial 0x11D."""
    exp, log = [0] * 512, [0] * 256
    x = 1
    for i in range(255):
        exp[i], log[x] = x, i
        x <<= 1
        if x & 0x100:
            x ^= 0x11D
    for i in range(255, 512):
        exp[i] = exp[i - 255]
    gen = [1]
    for i in range(n_ec):
        nxt = [0] * (len(gen) + 1)
        for j, g in enumerate(gen):
            nxt[j] ^= g
            if g:
                nxt[j + 1] ^= exp[log[g] + i]
        gen = nxt
    rem = [0] * n_ec
    for b in data:
        f = b ^ rem[0]
        rem = rem[1:] + [0]
        if f:
            for j in range(n_ec):
                if gen[j + 1]:
                    rem[j] ^= exp[log[gen[j + 1]] + log[f]]
    return rem


def build_codewords(text):
    raw = text.encode('utf-8')
    if len(raw) > 53:
        raise ValueError('text too long for version 3-L (max 53 bytes)')
    bits = '0100' + format(len(raw), '08b') + ''.join(format(b, '08b') for b in raw)
    bits += '0' * min(4, DATA_CW * 8 - len(bits))
    bits += '0' * (-len(bits) % 8)
    cw = [int(bits[i:i + 8], 2) for i in range(0, len(bits), 8)]
    pad = [0xEC, 0x11]
    while len(cw) < DATA_CW:
        cw.append(pad[(len(cw) - len(bits) // 8) % 2])
    return cw + rs_encode(cw, EC_CW)


def blank():
    return [[None] * SIZE for _ in range(SIZE)]


def put_function_patterns(m):
    def finder(r, c):
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                rr, cc = r + dr, c + dc
                if 0 <= rr < SIZE and 0 <= cc < SIZE:
                    on = 0 <= dr <= 6 and 0 <= dc <= 6 and (
                        dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4))
                    m[rr][cc] = on
    finder(0, 0); finder(0, SIZE - 7); finder(SIZE - 7, 0)
    for i in range(8, SIZE - 8):                      # timing
        m[6][i] = m[i][6] = (i % 2 == 0)
    for dr in range(-2, 3):                           # alignment pattern at (22,22)
        for dc in range(-2, 3):
            m[22 + dr][22 + dc] = max(abs(dr), abs(dc)) != 1
    m[SIZE - 8][8] = True                             # dark module


def format_bits(mask):
    data = (0b01 << 3) | mask                         # error level L = 01
    v = data << 10
    for i in range(14, 9, -1):
        if v >> i & 1:
            v ^= 0x537 << (i - 10)
    return ((data << 10) | v) ^ 0x5412


def place_format(m, mask):
    f = format_bits(mask)
    bit = lambda i: bool(f >> i & 1)
    for i in range(6):
        m[i][8] = bit(i)
    m[7][8], m[8][8], m[8][7] = bit(6), bit(7), bit(8)
    for i in range(9, 15):
        m[8][14 - i] = bit(i)
    for i in range(8):
        m[8][SIZE - 1 - i] = bit(i)
    for i in range(8, 15):
        m[SIZE - 15 + i][8] = bit(i)
    m[SIZE - 8][8] = True


MASKS = [lambda r, c: (r + c) % 2 == 0, lambda r, c: r % 2 == 0, lambda r, c: c % 3 == 0,
         lambda r, c: (r + c) % 3 == 0, lambda r, c: (r // 2 + c // 3) % 2 == 0,
         lambda r, c: (r * c) % 2 + (r * c) % 3 == 0, lambda r, c: ((r * c) % 2 + (r * c) % 3) % 2 == 0,
         lambda r, c: ((r + c) % 2 + (r * c) % 3) % 2 == 0]


def penalty(m):
    p = 0
    for g in (m, list(zip(*m))):
        for row in g:
            run = 1
            for i in range(1, SIZE):
                if row[i] == row[i - 1]:
                    run += 1
                else:
                    p += run - 2 if run >= 5 else 0
                    run = 1
            p += run - 2 if run >= 5 else 0
    for r in range(SIZE - 1):
        for c in range(SIZE - 1):
            if m[r][c] == m[r][c + 1] == m[r + 1][c] == m[r + 1][c + 1]:
                p += 3
    pat = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    for g in (m, list(zip(*m))):
        for row in g:
            row = [int(x) for x in row]
            for i in range(SIZE - 10):
                if row[i:i + 11] == pat or row[i:i + 11] == pat[::-1]:
                    p += 40
    dark = sum(map(sum, ([int(x) for x in r] for r in m)))
    p += 10 * (abs(dark * 100 // (SIZE * SIZE) - 50) // 5)
    return p


def make(text):
    cw = build_codewords(text)
    bits = ''.join(format(b, '08b') for b in cw)
    base = blank()
    put_function_patterns(base)
    reserved = [[v is not None for v in row] for row in base]
    for i in range(9):                                # format-info areas
        reserved[8][i] = reserved[i][8] = True
    for i in range(8):
        reserved[8][SIZE - 1 - i] = reserved[SIZE - 1 - i][8] = True
    best = None
    for k, fn in enumerate(MASKS):
        m = [row[:] for row in base]
        i, up, c = 0, True, SIZE - 1
        while c > 0:
            if c == 6:
                c -= 1
            rows = range(SIZE - 1, -1, -1) if up else range(SIZE)
            for r in rows:
                for cc in (c, c - 1):
                    if not reserved[r][cc]:
                        bit = i < len(bits) and bits[i] == '1'
                        i += 1
                        m[r][cc] = bit != fn(r, cc)
            up = not up
            c -= 2
        place_format(m, k)
        s = penalty(m)
        if best is None or s < best[0]:
            best = (s, m)
    return best[1]


def to_svg(m, quiet=2):
    n = SIZE + 2 * quiet
    d = ''.join(f'M{c + quiet} {r + quiet}h1v1h-1z' for r in range(SIZE) for c in range(SIZE) if m[r][c])
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {n} {n}" shape-rendering="crispEdges">'
            f'<rect width="{n}" height="{n}" fill="#fff"/><path d="{d}" fill="#000"/></svg>')


if __name__ == '__main__':
    print(to_svg(make(sys.argv[1])))
