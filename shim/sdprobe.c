#include <stdint.h>
#include "console.h"
#define RD(a)    (*(volatile uint32_t *)(uintptr_t)(a))
#define WR(a, v) (*(volatile uint32_t *)(uintptr_t)(a) = (uint32_t)(v))
#define ALN(x, a) (((x) + (a) - 1) & ~((uint32_t)(a) - 1))
#define MSG_RAM  0x045f0000UL
#define MSG_LEN  0x7000u
#define DOORBELL (0x0f111000UL + 8)
#define GCC      0x01400000UL
#define SDHCI    0x04784000UL
static void sd_stage2(void);
static void sd_stage3(uint32_t, uint32_t);
#define LCID     1u
struct pipe { uint32_t len; uintptr_t tail, head, fifo; };
static struct pipe rx, tx;
static uint32_t msgid, rxlen, rxbuf[64], rcid;
static int ver_done, open_sent, open_rx, open_ack, reply_ok, reply_st, verretry;

static inline uint64_t now(void) { uint64_t t; __asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t)); return t; }
static uint64_t frq(void) { uint64_t f; __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f)); return f; }
static void udelay(uint32_t us) { uint64_t e = now() + frq() / 1000000 * us; while (now() < e) ; }
static int same(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }

static uint32_t rx_avail(void) { uint32_t h = RD(rx.head), t = RD(rx.tail); return h < t ? rx.len - t + h : h - t; }
static void rx_peek(uint32_t *o, uint32_t off, uint32_t cnt) {
	uint32_t t = RD(rx.tail) + off;
	if (t >= rx.len) t -= rx.len;
	for (uint32_t i = 0; i < cnt / 4; i++) { o[i] = RD(rx.fifo + t); t += 4; if (t >= rx.len) t = 0; }
}
static void rx_adv(uint32_t cnt) { uint32_t t = RD(rx.tail) + cnt; if (t >= rx.len) t -= rx.len; WR(rx.tail, t); }
static uint32_t tx_avail(void) { uint32_t h = RD(tx.head), t = RD(tx.tail); return t <= h ? tx.len - h + t : t - h; }
static uint32_t tx_words(uint32_t head, const uint32_t *in, uint32_t cnt) {
	for (uint32_t i = 0; i < cnt / 4; i++) { WR(tx.fifo + head, in[i]); head += 4; if (head >= tx.len) head = 0; }
	return head;
}
static void tx_write(const uint32_t *hdr, uint32_t hlen, const uint32_t *data, uint32_t dlen) {
	uint32_t pad2[2] = { 0, 0 }, tlen = hlen + dlen, adl = dlen & ~3u, pad, head;
	if (adl != dlen) { const uint8_t *s = (const uint8_t *)data + adl; uint8_t *d = (uint8_t *)pad2; for (uint32_t i = 0; i < dlen - adl; i++) d[i] = s[i]; }
	head = RD(tx.head);
	head = tx_words(head, hdr, hlen);
	if (adl) head = tx_words(head, data, adl);
	pad = ALN(tlen, 8) - (tlen & ~3u);
	if (pad) head = tx_words(head, pad2, pad);
	WR(tx.head, head);
}
static int gl_tx(const uint32_t *hdr, uint32_t hlen, const uint32_t *data, uint32_t dlen) {
	uint32_t tlen = hlen + dlen;
	uint64_t end = now() + 2 * frq();
	if (tlen >= tx.len) return -1;
	while (tx_avail() < tlen) { if (now() > end) return -2; udelay(50); }
	tx_write(hdr, hlen, data, dlen);
	__asm__ volatile("dsb sy" ::: "memory");
	WR(DOORBELL, 1);
	return 0;
}
static int send_ctrl(uint32_t cmd, uint32_t p1, uint32_t p2) { uint32_t w[2] = { cmd | (p1 << 16), p2 }; return gl_tx(w, 8, 0, 0); }
static int send_open(void) {
	static const char nm[] = "rpm_requests";
	uint32_t b[6]; uint8_t *n = (uint8_t *)b + 8;
	for (int i = 0; i < 6; i++) b[i] = 0;
	b[0] = 2 | (LCID << 16); b[1] = sizeof(nm);
	for (unsigned i = 0; i < sizeof(nm); i++) n[i] = nm[i];
	return gl_tx(b, 24, 0, 0);
}
static void parse_reply(void) {
	uint32_t end, off, st = 0;
	if (rxlen < 8 || rxbuf[0] != 0x00716572 || rxbuf[1] < 8) return;
	end = 8 + rxbuf[1]; if (end > rxlen) end = rxlen;
	for (off = 8; off + 8 <= end;) {
		if (rxbuf[off / 4] == 0x00727265) st = 1;
		off = ALN(off + 8 + rxbuf[off / 4 + 1], 4);
	}
	reply_st = st; reply_ok = 1;
}
static int rx_process(void) {
	uint32_t hdr[4], ob[10];
	for (;;) {
		uint32_t avail = rx_avail();
		if (avail < 8) return 0;
		rx_peek(hdr, 0, 8);
		uint32_t cmd = hdr[0] & 0xffff, p1 = hdr[0] >> 16, p2 = hdr[1];
		switch (cmd) {
		case 0: rx_adv(8); if (p1 && send_ctrl(1, 1, 0)) return -1; break;
		case 1: rx_adv(8);
			if (p1 == 1 && p2 != 0 && verretry++ < 3) { if (send_ctrl(0, 1, 0)) return -1; } else ver_done = 1;
			break;
		case 2: {
			uint32_t nl = p2 & 0xffff, ex;
			if (!nl || nl > 32) return -3;
			ex = ALN(nl, 8);
			if (avail < 8 + ex) return 0;
			for (int i = 0; i < 10; i++) ob[i] = 0;
			rx_peek(ob, 0, 8 + ex);
			((uint8_t *)ob)[8 + nl - 1] = 0;
			rx_adv(8 + ex);
			if (same((const char *)ob + 8, "rpm_requests")) { rcid = p1; open_rx = 1; if (send_ctrl(4, rcid, 0)) return -1; }
			break; }
		case 4: rx_adv(8); if (p1 == LCID) open_ack = 1; break;
		case 3: rx_adv(8); if (send_ctrl(11, p1, 0)) return -1; break;
		case 11: rx_adv(8); break;
		case 13: rx_adv(8); WR(DOORBELL, 1); break;
		case 9: case 12: {
			uint32_t chunk, left;
			if (avail < 16) return 0;
			rx_peek(hdr, 0, 16); chunk = hdr[2]; left = hdr[3];
			if (avail < 16 + chunk) return 0;
			if (rxlen + ALN(chunk, 4) <= sizeof(rxbuf) && !(rxlen & 3)) { rx_peek(rxbuf + rxlen / 4, 16, ALN(chunk, 4)); rxlen += chunk; } else rxlen = 0;
			rx_adv(ALN(16 + chunk, 8));
			if (!left) { parse_reply(); rxlen = 0; }
			break; }
		default: return -4;
		}
	}
}
static int rpm_write(uint32_t type, uint32_t id, const uint32_t *kv, int nkv) {
	uint32_t pkt[24], hdr[4], count = nkv * 12, size = 28 + count;
	uint64_t end; int r;
	pkt[0] = 0x00716572; pkt[1] = 20 + count; pkt[2] = msgid++; pkt[3] = 0; pkt[4] = type; pkt[5] = id; pkt[6] = count;
	for (int i = 0; i < nkv; i++) { pkt[7 + i * 3] = kv[i * 2]; pkt[8 + i * 3] = 4; pkt[9 + i * 3] = kv[i * 2 + 1]; }
	hdr[0] = 9 | (LCID << 16); hdr[1] = 0; hdr[2] = size; hdr[3] = 0;
	if ((r = rx_process())) return r;
	reply_ok = 0; rxlen = 0;
	if ((r = gl_tx(hdr, 16, pkt, size))) return r;
	end = now() + 2 * frq();
	while (!reply_ok) { if ((r = rx_process())) return r; if (now() > end) return -5; udelay(50); }
	return reply_st ? -6 : 0;
}
static int ldo(uint32_t id, uint32_t uv) { uint32_t kv[4] = { 0x6e657773, 1, 0x7675, uv }; return rpm_write(0x616f646c, id, kv, 2); }
static int parse_toc(void) {
	uint32_t toc[64], i, n, got = 0;
	for (i = 0; i < 64; i++) toc[i] = RD(MSG_RAM + MSG_LEN - 256 + i * 4);
	if (toc[0] != 0x67727430) { con_hex("RPM toc", toc[0]); return -1; }
	n = toc[1]; if (n > 20) return -2;
	for (i = 0; i < n; i++) {
		uint32_t id = toc[2 + i * 3], off = toc[3 + i * 3], sz = toc[4 + i * 3];
		struct pipe *p = id == 0x72326170 ? &rx : id == 0x61703272 ? &tx : 0;
		if (!p || off > MSG_LEN || off + sz > MSG_LEN) continue;
		p->len = sz; p->tail = MSG_RAM + off; p->head = p->tail + 4; p->fifo = p->tail + 8; got++;
	}
	return got == 2 ? 0 : -3;
}
static int glink_up(void) {
	uint64_t end = now() + 5 * frq();
	WR(tx.head, 0); WR(rx.tail, 0); msgid = 1;
	if (send_ctrl(0, 1, 0)) return -1;
	while (!(open_rx && open_ack)) {
		int r = rx_process(); if (r) return r;
		if (ver_done && !open_sent) { if (send_open()) return -2; open_sent = 1; }
		if (now() > end) return -3;
		udelay(50);
	}
	return 0;
}
static int cbcr(uint32_t reg) {
	WR(GCC + reg, RD(GCC + reg) | 1);
	for (int i = 0; i < 1000; i++) { if (!(RD(GCC + reg) >> 31)) return 0; udelay(10); }
	return -1;
}
static int sdcc2_clocks(void) {
	int a = cbcr(0x1e008), b = cbcr(0x1e004), u = 0;
	WR(GCC + 0x1e014, 1);
	WR(GCC + 0x1e018, ~(4u - 1u) & 0xff);
	WR(GCC + 0x1e01c, ~4u & 0xff);
	WR(GCC + 0x1e010, 23u | (2u << 12));
	WR(GCC + 0x1e00c, RD(GCC + 0x1e00c) | 3);
	for (int i = 0; i < 1000; i++) { if (!(RD(GCC + 0x1e00c) & 1)) break; udelay(10); u++; }
	con_hex2("SDCC2", "ahb=", (uint32_t)a, "apps=", (uint32_t)b);
	con_hex2("SDCC2", "cmd=", RD(GCC + 0x1e00c), "cfg=", RD(GCC + 0x1e010));
	return a | b | (u >= 1000 ? -1 : 0);
}
void sd_probe(void) {
	int r;
	con_clear(RED);
	con_str("SDPROBE", "start");
	r = parse_toc();
	con_hex2("RPM", "toc=", (uint32_t)r, "txlen=", tx.len);
	if (r) return;
	r = glink_up();
	con_hex2("GLINK", "up=", (uint32_t)r, "open=", (uint32_t)(open_sent | open_rx << 1 | open_ack << 2));
	if (r) return;
	con_hex("LDO22", (uint32_t)ldo(22, 2952000));
	con_hex("LDO5", (uint32_t)ldo(5, 2952000));
	{	/* citrus: vote rail CX dan MX GPU ke SVS agar driver GPU XNU bisa menyalakannya */
		uint32_t kv_en[2] = { 0x6e657773u, 1 }, kv_lv[2] = { 0x6c766c76u, 128 };
		int cx = rpm_write(0x78637772u, 0, kv_en, 1) | rpm_write(0x78637772u, 0, kv_lv, 1);
		int mx = rpm_write(0x786d7772u, 0, kv_en, 1) | rpm_write(0x786d7772u, 0, kv_lv, 1);
		con_hex2("GPURAIL", "cx=", (uint32_t)cx, "mx=", (uint32_t)mx);
	}
	udelay(20000);
	if (sdcc2_clocks()) return;
	con_hex2("SDHCI", "ver=", RD(SDHCI + 0xfc) >> 16, "cap0=", RD(SDHCI + 0x40));
	con_hex2("SDHCI", "cap1=", RD(SDHCI + 0x44), "pres=", RD(SDHCI + 0x24));
	con_hex2("MCI", "ver=", RD(SDHCI + 0x318), "gen=", RD(SDHCI + 0x320));
	sd_stage2();
	con_str("SDPROBE", "done");
}

#define R16(a)   (*(volatile uint16_t *)(uintptr_t)(a))
#define W16(a,v) (*(volatile uint16_t *)(uintptr_t)(a) = (uint16_t)(v))
#define R8(a)    (*(volatile uint8_t *)(uintptr_t)(a))
#define W8(a,v)  (*(volatile uint8_t *)(uintptr_t)(a) = (uint8_t)(v))
#define H(o)     (SDHCI + (o))

static uint32_t sd_resp[4];
static uint32_t sd_blk[128];

static int sd_reset(uint8_t mask) {
	W8(H(0x2f), mask);
	for (int i = 0; i < 1000; i++) { if (!(R8(H(0x2f)) & mask)) return 0; udelay(100); }
	return -1;
}
static uint32_t sd_pwr_ack(void) {
	uint32_t st = 0;
	for (int i = 0; i < 500; i++) { st = RD(H(0x240)); if (st) break; udelay(100); }
	if (!st) return 0;
	WR(H(0x248), st);
	WR(H(0x24c), ((st & 3) ? 1u : 0u) | ((st & 0xc) ? 4u : 0u));
	return st;
}
static int sd_cmd(uint32_t idx, uint32_t arg, uint32_t fl, int data) {
	uint16_t is = 0, es;
	int i;
	for (i = 0; i < 1000 && (RD(H(0x24)) & 3); i++) udelay(100);
	if (i == 1000) return -1;
	W16(H(0x30), 0xffff); W16(H(0x32), 0xffff);
	if (data) { W16(H(0x04), 0x7200); W16(H(0x06), 1); }
	WR(H(0x08), arg);
	W16(H(0x0c), data ? 0x10 : 0);
	W16(H(0x0e), (idx << 8) | fl);
	for (i = 0; i < 5000; i++) { is = R16(H(0x30)); if (is & 0x8001) break; udelay(100); }
	es = R16(H(0x32));
	if (i == 5000) { sd_reset(6); return -2; }
	if (is & 0x8000) { W16(H(0x32), es); sd_reset(6); con_hex2("CMDERR", "idx=", idx, "e=", (uint32_t)es << 16 | is); return -3; }
	W16(H(0x30), 1);
	for (i = 0; i < 4; i++) sd_resp[i] = RD(H(0x10 + 4 * i));
	return 0;
}
static int sd_read0(void) {
	int i, r = sd_cmd(17, 0, 0x3a, 1);
	if (r) return r;
	for (i = 0; i < 5000 && !(R16(H(0x30)) & 0x20); i++) udelay(100);
	if (i == 5000) return -10;
	for (i = 0; i < 128; i++) sd_blk[i] = RD(H(0x20));
	for (i = 0; i < 5000 && !(R16(H(0x30)) & 2); i++) udelay(100);
	W16(H(0x30), 0x23);
	return 0;
}
static void sd_stage2(void) {
	uint32_t st, ocr = 0, rca;
	int r, i;
	con_str("SD2", "init");
	if (sd_reset(1)) { con_str("SD2", "reset timeout"); return; }
	W16(H(0x34), 0x00ff); W16(H(0x36), 0xffff); W16(H(0x38), 0); W16(H(0x3a), 0);
	W8(H(0x2e), 0x0e);
	WR(H(0x244), 0xf);
	W8(H(0x29), 0x0c); W8(H(0x29), 0x0d);
	st = sd_pwr_ack();
	con_hex2("SD2", "pwrst=", st, "pwr=", R8(H(0x29)));
	W16(H(0x2c), 0x0001);
	for (i = 0; i < 1000 && !(R16(H(0x2c)) & 2); i++) udelay(100);
	W16(H(0x2c), 0x0005);
	udelay(20000);
	con_hex2("SD2", "clk=", R16(H(0x2c)), "pres=", RD(H(0x24)));
	r = sd_cmd(0, 0, 0, 0);
	con_hex("CMD0", (uint32_t)r);
	r = sd_cmd(8, 0x1aa, 0x1a, 0);
	con_hex2("CMD8", "r=", (uint32_t)r, "resp=", sd_resp[0]);
	for (i = 0; i < 100; i++) {
		if (sd_cmd(55, 0, 0x1a, 0)) break;
		if (sd_cmd(41, 0x40ff8000u, 0x02, 0)) break;
		ocr = sd_resp[0];
		if (ocr & 0x80000000u) break;
		udelay(20000);
	}
	con_hex2("ACMD41", "n=", (uint32_t)i, "ocr=", ocr);
	if (!(ocr & 0x80000000u)) return;
	r = sd_cmd(2, 0, 0x09, 0);
	con_hex2("CMD2", "r=", (uint32_t)r, "cid=", sd_resp[3]);
	r = sd_cmd(3, 0, 0x1a, 0);
	rca = sd_resp[0] >> 16;
	con_hex2("CMD3", "r=", (uint32_t)r, "rca=", rca);
	r = sd_cmd(7, rca << 16, 0x1b, 0);
	con_hex("CMD7", (uint32_t)r);
	if (!(ocr & 0x40000000u)) sd_cmd(16, 512, 0x1a, 0);
	r = sd_read0();
	con_hex2("BLK0", "r=", (uint32_t)r, "w0=", sd_blk[0]);
	con_hex2("BLK0", "w1=", sd_blk[1], "sig=", sd_blk[127]);
	sd_stage3(rca, sd_blk[0]);
}

static uint32_t sd_sum;
static void sd_rcg3(uint32_t cfg) {
	WR(GCC + 0x1e010, cfg);
	WR(GCC + 0x1e00c, RD(GCC + 0x1e00c) | 1);
	for (int i = 0; i < 1000 && (RD(GCC + 0x1e00c) & 1); i++) udelay(10);
}
static int sd_readn(uint32_t lba, uint32_t n) {
	uint16_t is = 0;
	int i, b;
	for (i = 0; i < 1000 && (RD(H(0x24)) & 3); i++) udelay(100);
	if (i == 1000) return -1;
	W16(H(0x30), 0xffff); W16(H(0x32), 0xffff);
	W16(H(0x04), 0x7200); W16(H(0x06), n);
	WR(H(0x08), lba);
	W16(H(0x0c), 0x0036);
	W16(H(0x0e), (18 << 8) | 0x3a);
	for (b = 0; b < (int)n; b++) {
		for (i = 0; i < 200000; i++) { is = R16(H(0x30)); if (is & 0x8020) break; udelay(10); }
		if ((is & 0x8000) || !(is & 0x20)) { sd_reset(6); return -2; }
		W16(H(0x30), 0x20);
		for (i = 0; i < 128; i++) sd_sum ^= RD(H(0x20));
	}
	for (i = 0; i < 200000; i++) { is = R16(H(0x30)); if (is & 0x8002) break; udelay(10); }
	if ((is & 0x8000) || !(is & 2)) { sd_reset(6); return -4; }
	W16(H(0x30), 3);
	return 0;
}
static void sd_stage3(uint32_t rca, uint32_t w0old) {
	int r;
	uint64_t t0, t1;
	uint32_t s1, s2;
	r = sd_cmd(55, rca << 16, 0x1a, 0);
	if (!r) r = sd_cmd(6, 2, 0x1a, 0);
	con_hex("ACMD6", (uint32_t)r);
	if (r) return;
	W8(H(0x28), R8(H(0x28)) | 2);
	W16(H(0x2c), R16(H(0x2c)) & ~4);
	sd_rcg3(0x0217);
	W16(H(0x2c), R16(H(0x2c)) | 4);
	udelay(2000);
	con_hex2("SD3", "hc=", R8(H(0x28)), "rcg=", RD(GCC + 0x1e00c));
	r = sd_read0();
	con_hex2("SD3", "r=", (uint32_t)r, "same=", sd_blk[0] == w0old);
	sd_sum = 0; t0 = now(); r = sd_readn(0, 2048); t1 = now(); s1 = sd_sum;
	con_hex2("SD3", "r=", (uint32_t)r, "ms=", (uint32_t)((t1 - t0) * 1000 / frq()));
	sd_sum = 0; r = sd_readn(0, 2048); s2 = sd_sum;
	con_hex2("SD3", "sum1=", s1, "sum2=", s2);
}
