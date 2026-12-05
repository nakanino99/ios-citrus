#include <stdint.h>
#include "console.h"
#define RD(a) (*(volatile uint32_t *)(uintptr_t)(a))
#define MDP 0x05e01000UL
static void wait_ms(uint32_t ms)
{
	uint64_t f, t0, t;
	__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
	__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t0));
	do {
		__asm__ volatile("isb; mrs %0, cntvct_el0" : "=r"(t));
	} while (t - t0 < f / 1000 * ms);
}
void mdp_dump(void)
{
	uintptr_t i0 = MDP + 0x6a000, i1 = MDP + 0x6a800;
	uint32_t a0, a1;
	con_clear(RED);
	con_str("MDPDUMP", "start");
	for (uint32_t n = 0; n < 5; n++) {
		uintptr_t c = MDP + 0x1000 + n * 0x200;
		con_hex2("CTL", "n=", n, "top=", RD(c + 0x14));
		con_hex2("CTL", "lay0=", RD(c), "ifact=", RD(c + 0xf4));
	}
	con_hex2("VIG0", "size=", RD(0x05e05000UL), "xy=", RD(0x05e05008UL));
	con_hex2("VIG0", "src=", RD(0x05e05014UL), "str=", RD(0x05e05024UL));
	con_hex2("INTF0", "en=", RD(i0), "cfg=", RD(i0 + 4));
	con_hex2("INTF1", "en=", RD(i1), "cfg=", RD(i1 + 4));
	a0 = RD(i0 + 0xac); a1 = RD(i1 + 0xac);
	wait_ms(200);
	con_hex2("FRAMES", "i0=", RD(i0 + 0xac) - a0, "i1=", RD(i1 + 0xac) - a1);
	con_hex2("INTF1", "vper=", RD(i1 + 0x0c), "vstart=", RD(i1 + 0x1c));
	con_str("MDPDUMP", "done");
}
