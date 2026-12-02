#include "TM4C123GH6PM.h"

#define BAUD 115200  // Change 9600 to 115200 for the second experiment

int main(void) {
    SYSCTL->RCGCUART |= 0x01;
    SYSCTL->RCGCGPIO |= 0x21;
    while ((SYSCTL->PRGPIO & 0x21) != 0x21) {}

    // UART0: PA0 = RX, PA1 = TX
    GPIOA->AFSEL |= 0x03;
    GPIOA->PCTL = (GPIOA->PCTL & ~0xFF) | 0x11;
    GPIOA->DEN |= 0x03;

    UART0->CTL = 0;
#if BAUD == 9600
    UART0->IBRD = 104;
    UART0->FBRD = 11;
#elif BAUD == 115200
    UART0->IBRD = 8;
    UART0->FBRD = 44;
#else
#error Supported baud rates: 9600 or 115200
#endif
    UART0->LCRH = 0x60;
    UART0->CC = 0x5;     // 16 MHz PIOSC
    UART0->CTL = 0x301;

    GPIOF->DIR |= 0x08;  // PF3: green LED
    GPIOF->DEN |= 0x08;

    while (1) {
        if (!(UART0->FR & 0x10)) {  // RX FIFO not empty (Polling)
            char c = UART0->DR;
            if (c == 'C') GPIOF->DATA |= 0x08;
            if (c == 'N') GPIOF->DATA &= ~0x08;

            if (c == 'C' || c == 'N') {
                while (UART0->FR & 0x20) {} // Wait if TX FIFO full
                UART0->DR = 'K';             // ACK: PF3 command applied
            }
        }
    }
}
