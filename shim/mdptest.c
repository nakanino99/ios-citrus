#include <stdint.h>
#include "console.h"
#define R32(a)    (*(volatile uint32_t *)(uintptr_t)(a))
#define W32(a, v) (*(volatile uint32_t *)(uintptr_t)(a) = (uint32_t)(v))
#define VIG0   0x05e05000UL
#define CTL0   0x05e02000UL
#define INTF1  (0x05e01000UL + 0x6a800)
#define BOOT   0x5c000000UL
#define STRIDE 4320u
#define ROWS   600u
static void wait_ms(uint32_t ms)
{
	uint64_t f, t0, t;
	__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
	__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t0));
	do {
		__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t));
	} while (t - t0 < f / 1000 * ms);
}
static void band(uintptr_t pa, uint32_t color)
{
	volatile uint32_t *p = (volatile uint32_t *)pa;
	for (uint32_t i = 0; i < ROWS * STRIDE / 4; i++)
		p[i] = color;
	__asm__ volatile("dsb sy" ::: "memory");
}
static uint32_t flip(uint64_t pa)
{
	uint32_t t;
	W32(VIG0 + 0x14, pa);
	W32(VIG0 + 0x24, STRIDE);
	W32(CTL0 + 0x18, 0x20001);
	for (t = 0; t < 250 && (R32(CTL0 + 0x18) & 0x20001); t++)
		wait_ms(1);
	return t;
}
static void one(const char *tag, uintptr_t pa, uint32_t color)
{
	uint32_t f0, f1, tm, fl;
	band(pa, color);
	f0 = R32(INTF1 + 0xac);
	tm = flip(pa);
	wait_ms(3000);
	f1 = R32(INTF1 + 0xac);
	fl = R32(CTL0 + 0x18);
	flip(BOOT);
	con_hex2(tag, "flush_ms=", tm, "fl=", fl);
	con_hex2(tag, "frames=", f1 - f0, "pa=", (uint32_t)pa);
}
void mdp_test(void)
{
	con_str("MDPTEST", "A green 3s");
	one("TEST A", 0x5c600000UL, 0xff00ff00u);
	con_str("MDPTEST", "B blue 3s");
	one("TEST B", 0xb8000000UL, 0xff0000ffu);
	con_str("MDPTEST", "done");
}
