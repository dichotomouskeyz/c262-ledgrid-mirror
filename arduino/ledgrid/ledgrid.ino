// LED Control for the 15x15 panel. Receives frames from ledgrid.py over USB serial.
//
// Frame: 0xA5 0x5A, then 675 bytes (225 LEDs x R,G,B already in strip order), then 1 checksum byte
// (sum of the 675 bytes & 0xFF). After each frame the board replies 'K' so the computer never
// sends while FastLED.show() has interrupts off (which would drop serial bytes on an Uno).
//
// Needs the FastLED library (Arduino IDE: Tools > Manage Libraries > FastLED).

#include <FastLED.h>

#define DATA_PIN   6        // through a 330 ohm resistor to the strip's DIN
#define NUM_LEDS   225
#define BAUD       500000   // must match --baud in ledgrid.py
#define MAX_MA     4000     // power cap; keep below your 5 V supply's rating

CRGB leds[NUM_LEDS];

void setup() {
  FastLED.addLeds<WS2812B, DATA_PIN, GRB>(leds, NUM_LEDS);
  FastLED.setMaxPowerInVoltsAndMilliamps(5, MAX_MA);
  FastLED.clear(true);

  // Power-on self test: one red, green, blue sweep so wiring problems show before the computer connects.
  const CRGB test[] = {CRGB::Red, CRGB::Green, CRGB::Blue};
  for (CRGB c : test) {
    fill_solid(leds, NUM_LEDS, c);
    FastLED.setBrightness(40);
    FastLED.show();
    delay(250);
  }
  FastLED.setBrightness(255);
  FastLED.clear(true);

  Serial.begin(BAUD);
  Serial.setTimeout(100);
  Serial.write('R');  // ready
}

static bool waitHeader() {
  // Slide through incoming bytes until we see 0xA5 0x5A (prev survives calls if the pair is split).
  static int prev = -1;
  while (true) {
    if (!Serial.available()) return false;
    int b = Serial.read();
    if (prev == 0xA5 && b == 0x5A) { prev = -1; return true; }
    prev = b;
  }
}

void loop() {
  if (!Serial.available() || !waitHeader()) return;

  uint8_t *buf = (uint8_t *)leds;  // CRGB is 3 packed bytes, so the payload goes straight in
  size_t got = Serial.readBytes(buf, NUM_LEDS * 3);

  uint8_t sum = 0;
  for (size_t i = 0; i < got; i++) sum += buf[i];
  uint8_t expected = 0;
  bool haveSum = Serial.readBytes(&expected, 1) == 1;

  if (got == NUM_LEDS * 3 && haveSum && sum == expected) {
    FastLED.show();
  }
  Serial.write('K');  // ack either way so the computer keeps going
}
