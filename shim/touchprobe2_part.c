/* ---- Touch FT8719 tahap 2: unduh firmware (PRAM+ECC), jalankan app, baca sentuhan. Port dari Ft8719SpiTouchDxe.c.
 * Butuh touchprobe_part.c lebih dulu (gp_*, spi_byte, fts_xfer, crc_kermit) dan ft8719_fw.h di folder shim. */
#include "ft8719_fw.h"   /* static const uint8_t ft8719_fw[131072] */

static int t2_run;
static uint8_t t2_tx[34000], t2_rx[34000], t2_cmd[33000];

static void t2_zero(uint8_t *p, unsigned n) { for (unsigned i = 0; i < n; i++) p[i] = 0; }
static void t2_copy(uint8_t *d, const uint8_t *s, unsigned n) { for (unsigned i = 0; i < n; i++) d[i] = s[i]; }

static int t2_idle(void) {
	uint8_t want = t2_run ? 1 : 0;
	for (int i = 0; i < 100; i++) {
		uint8_t a[2] = { 0x05, 0 }, b[2] = { 0, 0 };
		udelay(150);
		fts_xfer(a, b, 2);
		if ((b[1] & 0x81) == want) return b[1];
	}
	return -1;
}
static int t2_cmdpkg(uint8_t ctrl, const uint8_t *cmd, unsigned n) {
	uint8_t a[16], b[16];
	if (!n || n > 12) return -1;
	t2_zero(a, 16); t2_zero(b, 16);
	a[0] = 0xc0; a[1] = (uint8_t)(ctrl | (n & 0xf));
	for (unsigned i = 0; i < n; i++) a[2 + i] = cmd[i];
	fts_xfer(a, b, 2 + n);
	return 0;
}
static int t2_bootwrite(const uint8_t *cmd, unsigned cl, const uint8_t *data, unsigned dl) {
	uint8_t tmp[16];
	if (t2_idle() < 0) return -1;
	t2_copy(tmp, cmd, cl);
	if (t2_run && data && dl) { tmp[cl++] = (uint8_t)(dl >> 8); tmp[cl++] = (uint8_t)dl; }
	if (t2_cmdpkg(0x00, tmp, cl) < 0) return -1;
	if (data && dl) {
		if (t2_idle() < 0) return -1;
		t2_tx[0] = 0x3f;
		t2_copy(t2_tx + 1, data, dl);
		fts_xfer(t2_tx, t2_rx, 1 + dl);
	}
	return 0;
}
static int t2_write(const uint8_t *buf, unsigned len) {
	unsigned cl = 1;
	if (len == 1) return t2_bootwrite(buf, 1, 0, 0);
	if (!t2_run) {
		if (buf[0] == 0xae || buf[0] == 0x85 || buf[0] == 0xf2) cl = 6;
		else if (buf[0] == 0xcc) cl = 7;
	}
	return t2_bootwrite(buf, cl, buf + cl, len - cl);
}
static int t2_read(const uint8_t *cmd, unsigned cl, uint8_t *out, unsigned dl) {
	if (cmd && cl) {
		uint8_t tmp[16];
		if (t2_idle() < 0) return -1;
		t2_copy(tmp, cmd, cl);
		if (t2_run) { tmp[cl++] = (uint8_t)(dl >> 8); tmp[cl++] = (uint8_t)dl; }
		if (t2_cmdpkg(0xa0, tmp, cl) < 0) return -1;
		if (t2_idle() < 0) return -1;
	}
	if (out && dl) {
		unsigned tl = 1 + dl + 2;
		t2_zero(t2_tx, tl); t2_zero(t2_rx, tl);
		t2_tx[0] = 0x3f;
		fts_xfer(t2_tx, t2_rx, tl);
		t2_copy(out, t2_rx + 1, dl);
		if (crc_kermit(t2_rx + 1, dl) != (uint16_t)((t2_rx[tl - 1] << 8) | t2_rx[tl - 2])) return -2;
	}
	return 0;
}
static int t2_fastdl(void) {
	uint8_t reg = 0xdb, v = 0, c[6] = { 0xf2, 0x00, 0x78, 0x0a, 0x00, 0x02 }, f[2] = { 0, 0 };
	if (t2_read(&reg, 1, &v, 1) < 0) return 0;
	if (t2_read(c, 6, f, 2) < 0) return 0;
	return v >= 0x18 && f[0] == 0x55;
}
static int t2_pram(const uint8_t *buf, unsigned len, int fd) {
	unsigned ps = fd ? (32 * 1024 - 16) : (4 * 1024 - 4);
	unsigned np = (len + ps - 1) / ps;
	for (unsigned i = 0; i < np; i++) {
		unsigned off = i * ps;
		unsigned pl = (i == np - 1 && (len % ps)) ? (len % ps) : ps;
		t2_cmd[0] = 0xae;
		t2_cmd[1] = (uint8_t)(off >> 16); t2_cmd[2] = (uint8_t)(off >> 8); t2_cmd[3] = (uint8_t)off;
		t2_cmd[4] = (uint8_t)(pl >> 8); t2_cmd[5] = (uint8_t)pl;
		t2_copy(t2_cmd + 6, buf + off, pl);
		if (t2_write(t2_cmd, 6 + pl) < 0) return -(int)(i + 1);
		if (!fd) udelay(3000);
	}
	return 0;
}
static uint16_t t2_ecc_host(const uint8_t *d, unsigned len) {
	uint16_t e = 0, coef = (uint16_t)((1u << 15) + (1u << 10) + (1u << 3));
	for (unsigned i = 0; i < len; i += 2) {
		e ^= (uint16_t)((d[i] << 8) | d[i + 1]);
		for (int j = 0; j < 16; j++) e = (e & 1) ? (uint16_t)((e >> 1) ^ coef) : (uint16_t)(e >> 1);
	}
	return e;
}
static int t2_ecc_tp(unsigned len, uint16_t *ecc) {
	uint8_t c[7] = { 0xcc, 0, 0, 0, (uint8_t)(len >> 16), (uint8_t)(len >> 8), (uint8_t)len }, v[2] = { 0, 0 };
	if (t2_write(c, 7) < 0) return -1;
	udelay(2000);
	c[0] = 0xce;
	for (int i = 0; i < 100; i++) {
		if (t2_read(c, 1, v, 1) < 0) return -1;
		if (v[0] == 0) break;
		udelay(1000);
	}
	c[0] = 0xcd;
	if (t2_read(c, 1, v, 2) < 0) return -1;
	*ecc = (uint16_t)((v[0] << 8) | v[1]);
	return 0;
}
static void t2_pins(void) {
	gp_cfg(P_CS, 3, 3, 1, 1);
	gp_cfg(P_RST, 3, 3, 1, 1);
	gp_cfg(P_IRQ, 3, 0, 0, 0);
	gp_cfg(P_SCLK, 0, 3, 1, 0);
	gp_cfg(P_MOSI, 0, 3, 1, 0);
	gp_cfg(P_MISO, 3, 0, 0, 0);
	gp_set(P_CS, 1); gp_set(P_RST, 1); gp_set(P_SCLK, 0);
}
static int t2_download(void) {
	uint8_t c, id[2] = { 0, 0 };
	int ok = 0, fd, r;
	unsigned codelen = ((unsigned)ft8719_fw[0x100] << 8) | ft8719_fw[0x101];
	uint16_t eh, et = 0;
	t2_run = 0;
	for (int loop = 0; loop < 5; loop++) {
		gp_set(P_RST, 0); udelay(10000);
		gp_set(P_RST, 1); udelay(8000);
		c = 0x55; t2_write(&c, 1); udelay(8000);
		c = 0x90;
		if (t2_read(&c, 1, id, 2) >= 0 && id[0] == 0x87 && id[1] == 0x19) { ok = 1; break; }
	}
	con_hex2("FW", "boot=", (uint32_t)ok, "pram=", codelen);
	if (!ok) return -1;
	fd = t2_fastdl();
	con_hex("FW fast", (uint32_t)fd);
	r = t2_pram(ft8719_fw, codelen, fd);
	con_hex("FW write", (uint32_t)r);
	if (r < 0) return -2;
	eh = t2_ecc_host(ft8719_fw, codelen);
	r = t2_ecc_tp(codelen, &et);
	con_hex2("FW ecc", "host=", eh, "tp=", et);
	if (r < 0 || eh != et) return -3;
	c = 0x08; t2_write(&c, 1);               /* START_APP */
	udelay(150000);
	t2_run = 1;
	{
		uint8_t a3 = 0, a6 = 0, ra = 0xa3, rb = 0xa6;
		int e1 = t2_read(&ra, 1, &a3, 1), e2 = t2_read(&rb, 1, &a6, 1);
		con_hex2("APP", "chip=", a3, "fw=", a6);
		con_hex2("APP", "e1=", (uint32_t)e1, "e2=", (uint32_t)e2);
	}
	return 0;
}
static void t2_touch(void) {
	uint8_t buf[64], c = 0x01;
	uint64_t end = now() + 60 * frq();
	unsigned lines = 0, frames = 0, errs = 0;
	int lx = -999, ly = -999, ln = 0;
	con_str("TS", "sentuh layar (60 dtk)");
	while (now() < end && lines < 16) {
		unsigned n, show = 0;
		int r;
		t2_zero(buf, 64);
		r = t2_read(&c, 1, buf + 1, 14);
		if (r < 0 || (buf[1] & 0xf0) != 0x90) r = t2_read(0, 0, buf + 1, 62);
		if (r < 0 || (buf[1] & 0xf0) != 0x90) { errs++; udelay(5000); continue; }
		frames++;
		n = buf[2] & 0x0f;
		if (n > 2 && n <= 10) { r = t2_read(&c, 1, buf + 1, 62); if (r < 0) { errs++; continue; } }
		if (n == 0 || n > 10) {
			if (ln) { con_str("TS", "angkat"); lines++; ln = 0; lx = ly = -999; }
			continue;
		}
		{
			unsigned ev = buf[3] >> 6;
			int x = ((buf[3] & 0x0f) << 8) | buf[4];
			int y = ((buf[5] & 0x0f) << 8) | buf[6];
			if (ev == 1) { continue; }
			if (!ln || n != (unsigned)ln) show = 1;
			else if ((x - lx) > 60 || (lx - x) > 60 || (y - ly) > 60 || (ly - y) > 60) show = 1;
			if (show) {
				con_hex2("TS", "x=", (uint32_t)x, "y=", (uint32_t)y);
				if (n >= 2) {
					int x1 = ((buf[9] & 0x0f) << 8) | buf[10];
					int y1 = ((buf[11] & 0x0f) << 8) | buf[12];
					con_hex2("TS2", "x=", (uint32_t)x1, "y=", (uint32_t)y1);
					lines++;
				}
				lines++;
				lx = x; ly = y; ln = (int)n;
			}
		}
		udelay(5000);
	}
	con_hex2("TS", "frames=", frames, "errs=", errs);
}
void ts_run2(void) {
	int r;
	con_str("TOUCH", "tahap 2: firmware");
	t2_pins();
	r = t2_download();
	con_hex("TOUCH dl", (uint32_t)r);
	if (r) return;
	t2_touch();
}
