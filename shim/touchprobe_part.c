/* ---- Probe touch FT8719 (SPI bit-bang lewat GPIO TLMM), port dari Ft8719SpiTouchDxe.c ----
 * Tile TLMM (mainline pinctrl-sm6115.c): gpio 6/7/71/80/93 = WEST (PA 0x500000), gpio 103 = SOUTH (PA 0x900000).
 * Register GPIO: CFG = tile + 0x1000*pin, IO = CFG + 4 (bit1 = nilai keluaran, bit0 = nilai masukan). */
#define TLW   0x00500000UL
#define TLS   0x00900000UL
#define P_MISO 6u
#define P_MOSI 7u
#define P_SCLK 71u
#define P_CS   80u
#define P_IRQ  93u
#define P_RST  103u

static uint8_t ts_tx[256], ts_rx[256];
static uint32_t ts_laststat;

static uint32_t gp_base(unsigned pin) { return (uint32_t)((pin == P_RST ? TLS : TLW) + pin * 0x1000UL); }
static void gp_cfg(unsigned pin, unsigned pull, unsigned drive, int out, int high) {
	uint32_t b = gp_base(pin), c;
	if (out) WR(b + 4, (RD(b + 4) & ~2u) | (high ? 2u : 0u));
	c = RD(b) & ~0x3ffu;                         /* mux 0 = GPIO */
	c |= pull | (drive << 6) | (out ? 0x200u : 0u);
	WR(b, c);
}
static void gp_set(unsigned pin, int v) { uint32_t b = gp_base(pin) + 4; WR(b, (RD(b) & ~2u) | (v ? 2u : 0u)); }
static int gp_get(unsigned pin) { return (int)(RD(gp_base(pin) + 4) & 1u); }

static uint8_t spi_byte(uint8_t t) {
	uint8_t r = 0;
	for (int bit = 7; bit >= 0; bit--) {
		gp_set(P_MOSI, (t >> bit) & 1);
		gp_set(P_SCLK, 1);
		r = (uint8_t)((r << 1) | gp_get(P_MISO));
		gp_set(P_SCLK, 0);
	}
	return r;
}
static void fts_xfer(const uint8_t *tx, uint8_t *rx, unsigned len) {
	gp_set(P_CS, 0); udelay(5);
	rx[0] = spi_byte(tx[0]); udelay(30);
	for (unsigned i = 1; i < len; i++) rx[i] = spi_byte(tx[i]);
	udelay(5); gp_set(P_CS, 1); udelay(150);
}
static uint16_t crc_kermit(const uint8_t *d, unsigned n) {
	uint16_t c = 0xffff;
	for (unsigned i = 0; i < n; i++) {
		c ^= d[i];
		for (int j = 0; j < 8; j++) c = (c & 1) ? (uint16_t)((c >> 1) ^ 0x8408) : (uint16_t)(c >> 1);
	}
	return c;
}
static int fts_idle(void) {                       /* chip masih di ROM boot: idle = status & 0x81 == 0 */
	for (int i = 0; i < 100; i++) {
		udelay(150);
		for (int k = 0; k < 8; k++) { ts_tx[k] = 0; ts_rx[k] = 0; }
		ts_tx[0] = 0x05;
		fts_xfer(ts_tx, ts_rx, 2);
		ts_laststat = ts_rx[1];
		if ((ts_rx[1] & 0x81) == 0) return (int)ts_rx[1];
	}
	return -1;
}
static void fts_cmdpkg(uint8_t ctrl, const uint8_t *cmd, unsigned n) {
	for (int k = 0; k < 32; k++) { ts_tx[k] = 0; ts_rx[k] = 0; }
	ts_tx[0] = 0xc0; ts_tx[1] = (uint8_t)(ctrl | (n & 0xf));
	for (unsigned i = 0; i < n; i++) ts_tx[2 + i] = cmd[i];
	fts_xfer(ts_tx, ts_rx, 2 + n);
}
static int fts_boot_cmd(uint8_t c) {              /* FtsWrite(&c, 1) */
	if (fts_idle() < 0) return -1;
	fts_cmdpkg(0x00, &c, 1);
	return 0;
}
static int fts_read2(uint8_t c, uint8_t *out) {   /* FtsRead(&c, 1, out, 2) dengan CRC, mode ROM boot */
	if (fts_idle() < 0) return -1;
	fts_cmdpkg(0xa0, &c, 1);
	if (fts_idle() < 0) return -2;
	for (int k = 0; k < 8; k++) { ts_tx[k] = 0; ts_rx[k] = 0; }
	ts_tx[0] = 0x3f;
	fts_xfer(ts_tx, ts_rx, 5);
	out[0] = ts_rx[1]; out[1] = ts_rx[2];
	uint16_t calc = crc_kermit(ts_rx + 1, 2);
	uint16_t got = (uint16_t)((ts_rx[4] << 8) | ts_rx[3]);
	return calc == got ? 0 : -3;
}
void ts_probe(void) {
	uint8_t id[2] = { 0, 0 };
	int r = -9, tries = 0;
	con_str("TOUCH", "ft8719 spi");
	con_hex2("TLMM", "rst=", RD(gp_base(P_RST)), "irq=", RD(gp_base(P_IRQ)));
	gp_cfg(P_CS, 3, 3, 1, 1);
	gp_cfg(P_RST, 3, 3, 1, 1);
	gp_cfg(P_IRQ, 3, 0, 0, 0);
	gp_cfg(P_SCLK, 0, 3, 1, 0);
	gp_cfg(P_MOSI, 0, 3, 1, 0);
	gp_cfg(P_MISO, 3, 0, 0, 0);
	gp_set(P_CS, 1); gp_set(P_RST, 1); gp_set(P_SCLK, 0);
	for (tries = 1; tries <= 5; tries++) {
		gp_set(P_RST, 0); udelay(10000);
		gp_set(P_RST, 1); udelay(8000);
		fts_boot_cmd(0x55);                     /* FTS_CMD_START1 */
		udelay(8000);
		r = fts_read2(0x90, id);                /* FTS_CMD_READ_ID */
		if (!r && id[0] == 0x87 && id[1] == 0x19) break;
	}
	con_hex2("TOUCH", "r=", (uint32_t)r, "try=", (uint32_t)tries);
	con_hex2("TOUCH", "id=", (uint32_t)((id[0] << 8) | id[1]), "stat=", ts_laststat);
	con_hex("TOUCH irq", (uint32_t)gp_get(P_IRQ));
	con_str("TOUCH", id[0] == 0x87 && id[1] == 0x19 ? "FT8719 ok" : "tidak menjawab");
}
