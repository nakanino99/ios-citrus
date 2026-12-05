#include <stdint.h>
#include "console.h"
#define DSI 0x05e94000UL
#define R(o)    (*(volatile uint32_t *)(DSI + (o)))
#define W(o, v) do { __asm__ volatile("dsb sy" ::: "memory"); R(o) = (v); __asm__ volatile("dsb sy" ::: "memory"); } while (0)
static uint8_t buf[64] __attribute__((aligned(64)));
static void us(uint32_t n)
{
	uint64_t f, t0, t;
	__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
	__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t0));
	do {
		__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t));
	} while (t - t0 < f / 1000000 * n);
}
static void ms(uint32_t n) { us(n * 1000); }
static int dsi_send(const uint8_t *hdr, const uint8_t *pl, uint32_t len, int hs)
{
	uint32_t ctrl, trig, dma, size = (4 + len + 3) & ~3u, i;
	int done = 0;
	for (i = 0; i < 64; i++) buf[i] = 0xff;
	for (i = 0; i < 4; i++) buf[i] = hdr[i];
	for (i = 0; i < len; i++) buf[4 + i] = pl[i];
	ctrl = R(0x004); trig = R(0x084);
	if ((trig & 7) != 4) W(0x084, (trig & ~7u) | 4);
	W(0x004, ctrl | 5);
	W(0x110, R(0x110) | 1);
	W(0x15c, 0);
	W(0x048, (uint32_t)(uintptr_t)buf);
	W(0x04c, size);
	dma = R(0x03c);
	W(0x03c, hs ? (dma & ~(1u << 26)) : (dma | (1u << 26)));
	W(0x090, 1);
	for (i = 0; i < 200 && !done; i++) {
		done = (R(0x110) & 1) != 0;
		if (!done) us(100);
	}
	W(0x110, R(0x110) | 1);
	W(0x03c, dma);
	W(0x004, ctrl);
	if (trig != R(0x084)) W(0x084, trig);
	return done;
}
static int level(uint32_t v, int hs)
{
	uint8_t c[3] = { 0x51, (uint8_t)(v >> 8), (uint8_t)v };
	uint8_t h[4] = { 3, 0, 0x39, 0xc0 };
	return dsi_send(h, c, 3, hs);
}
static int simple(uint8_t cmd, int hs)
{
	uint8_t h[4] = { cmd, 0, 0x05, 0x80 };
	return dsi_send(h, 0, 0, hs);
}
void dsi_test(void)
{
	con_clear(RED);
	con_str("DSITEST", "start");
	con_hex2("DSI", "ctrl=", R(0x004), "trig=", R(0x084));
	con_hex2("DSI", "dma=", R(0x03c), "buf=", (uint32_t)(uintptr_t)buf);
	con_str("STEP 1", "dim HS 3s");
	con_hex("HS dim done", level(0x0100, 1)); ms(3000);
	con_str("STEP 2", "full HS 2s");
	con_hex("HS full done", level(0x0fff, 1)); ms(2000);
	con_str("STEP 3", "dim LP 3s");
	con_hex("LP dim done", level(0x0100, 0)); ms(3000);
	con_str("STEP 4", "full LP 2s");
	con_hex("LP full done", level(0x0fff, 0)); ms(2000);
	con_str("STEP 5", "display off HS 3s");
	con_hex("HS 28 done", simple(0x28, 1)); ms(3000);
	con_hex("HS 29 done", simple(0x29, 1)); ms(2000);
	con_str("STEP 6", "display off LP 3s");
	con_hex("LP 28 done", simple(0x28, 0)); ms(3000);
	con_hex("LP 29 done", simple(0x29, 0)); ms(1000);
	level(0x0fff, 1); level(0x0fff, 0);
	con_hex2("DSI", "int=", R(0x110), "err=", R(0x0c4));
	con_str("DSITEST", "done");
}
