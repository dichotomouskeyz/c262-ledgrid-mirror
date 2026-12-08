#include <FastLED.h>

#define DATA_PIN   6
#define NUM_LEDS   225
#define BAUD       500000
#define MAX_MA     4000

CRGB leds[NUM_LEDS];

void setup() {
  FastLED.addLeds<WS2812B, DATA_PIN, GRB>(leds, NUM_LEDS);
  FastLED.setCorrection(TypicalLEDStrip);
  FastLED.setMaxPowerInVoltsAndMilliamps(5, MAX_MA);
  FastLED.clear(true);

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
  Serial.write('R');
}

static bool waitHeader() {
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

  uint8_t *buf = (uint8_t *)leds;
  size_t got = Serial.readBytes(buf, NUM_LEDS * 3);

  uint8_t sum = 0;
  for (size_t i = 0; i < got; i++) sum += buf[i];
  uint8_t expected = 0;
  bool haveSum = Serial.readBytes(&expected, 1) == 1;

  if (got == NUM_LEDS * 3 && haveSum && sum == expected) {
    FastLED.show();
  }
  Serial.write('K');
}
