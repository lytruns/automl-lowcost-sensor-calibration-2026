// Replay of recorded sensor readings on an ESP32 (Heltec WiFi LoRa 32), version 2.
// The host uploads a calibration model as a binary blob, the board stores it in
// a flash partition, maps it into memory and evaluates it on the recorded
// readings sent by the host. Linear, quadratic, tree-ensemble and multilayer
// perceptron models are supported, all in single-precision arithmetic.
//
// Serial protocol (460800 baud, one command per line; floats travel as 8 hex
// digits holding the IEEE-754 single-precision bit pattern):
//   I                -> board information
//   N <text>         -> label shown on the display
//   U <bytes> <crc>  -> upload a model blob: reply "GO", then raw bytes in
//                       chunks of 1024 (each acknowledged with 'k'), reply "OK <crc>"
//   P <h> <h> <h>    -> predict one record; reply "R <h>"
//   T <ms>           -> time evaluations for about <ms>; reply "T <reps> <model us> <empty-loop us>"
//   M <ms>           -> memory report and timing with the model read from flash,
//                       from a copy in RAM (when it fits in the heap) and from flash again
#include <Arduino.h>
#include <Wire.h>
#include <U8g2lib.h>
#include <esp_partition.h>
#include <esp_rom_crc.h>

U8G2_SSD1306_128X64_NONAME_F_HW_I2C oled(U8G2_R0, /*reset*/ 16, /*clock*/ 15, /*data*/ 4);

struct Node {
  float v;         // threshold (internal node) or prediction (leaf)
  uint16_t right;  // index of the right child, relative to the root of the tree
  uint8_t feat;    // input used by the node; 255 marks a leaf
  uint8_t pad;
};

struct Header {
  uint32_t magic;  // 'CALB'
  uint32_t kind;   // 0 linear, 1 quadratic, 2 tree ensemble, 3 multilayer perceptron
  uint32_t a;      // trees: number of trees; perceptron: number of weight layers
  uint32_t b;      // trees: number of nodes
};

static const esp_partition_t *part = nullptr;
static esp_partition_mmap_handle_t mapHandle = 0;
static const uint8_t *blob = nullptr;
static uint32_t blobSize = 0;
static const Header *hdr = nullptr;

static char label[28] = "waiting for host";
static uint32_t nDone = 0;
static float lastPred = 0.0f;
static float usPerInf = 0.0f;
static float ring[256][3];
static uint8_t ringPos = 0;
static char line[256];
static size_t lineLen = 0;
static uint8_t page[4096];

static float hexToFloat(const char *s, char **end) {
  uint32_t u = strtoul(s, end, 16);
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static uint32_t floatBits(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return u;
}

float __attribute__((noinline)) predict_linear(const float *p, const float *x) {
  float a = x[0] * p[0] + p[3];
  float b = x[1] * p[1] + p[4];
  float c = x[2] * p[2] + p[5];
  return p[6] + p[7] * a + p[8] * b + p[9] * c;
}

float __attribute__((noinline)) predict_quadratic(const float *p, const float *x) {
  float a = x[0] * p[0] + p[3];
  float b = x[1] * p[1] + p[4];
  float c = x[2] * p[2] + p[5];
  return p[6] + p[7] * a + p[8] * b + p[9] * c
         + p[10] * a * a + p[11] * a * b + p[12] * a * c
         + p[13] * b * b + p[14] * b * c + p[15] * c * c;
}

float __attribute__((noinline)) predict_trees(const uint32_t *root, const Node *nodes, uint32_t nTrees, const float *x) {
  float sum = 0.0f;
  for (uint32_t t = 0; t < nTrees; t++) {
    const Node *base = nodes + root[t];
    const Node *n = base;
    while (n->feat != 255) n = (x[n->feat] <= n->v) ? n + 1 : base + n->right;
    sum += n->v;
  }
  return sum / (float)nTrees;
}

// Layout after the header: 3 scale, 3 offset, sizes[layers + 1], then for each
// layer the weights (outputs x inputs, row-major) followed by the biases.
float __attribute__((noinline)) predict_mlp(const float *p, uint32_t layers, const float *x) {
  static float bufA[32], bufB[32];
  const uint32_t *sizes = (const uint32_t *)(p + 6);
  const float *w = p + 6 + layers + 1;
  float *in = bufA, *out = bufB;
  for (int i = 0; i < 3; i++) in[i] = x[i] * p[i] + p[3 + i];
  for (uint32_t l = 0; l < layers; l++) {
    uint32_t ni = sizes[l], no = sizes[l + 1];
    const float *bias = w + ni * no;
    for (uint32_t j = 0; j < no; j++) {
      float s = bias[j];
      const float *row = w + j * ni;
      for (uint32_t i = 0; i < ni; i++) s += row[i] * in[i];
      out[j] = (l + 1 < layers && s < 0.0f) ? 0.0f : s;
    }
    w = bias + no;
    float *tmp = in;
    in = out;
    out = tmp;
  }
  return in[0];
}

float __attribute__((noinline)) predict_none(const float *x) {
  return x[0];
}

static float predict(const float *x) {
  const float *p = (const float *)(hdr + 1);
  switch (hdr->kind) {
    case 0: return predict_linear(p, x);
    case 1: return predict_quadratic(p, x);
    case 2: return predict_trees((const uint32_t *)p, (const Node *)((const uint32_t *)p + hdr->a), hdr->a, x);
    default: return predict_mlp(p, hdr->a, x);
  }
}

// Times repeated passes over the last 256 records for about budget microseconds.
static void timeModel(uint32_t budget, uint32_t *reps, uint32_t *us) {
  volatile float acc = 0.0f;
  *reps = 0;
  uint32_t t0 = micros();
  do {
    for (int i = 0; i < 256; i++) acc += predict(ring[i]);
    *reps += 256;
  } while (micros() - t0 < budget);
  *us = micros() - t0;
}

static void show() {
  char buf[32];
  oled.clearBuffer();
  oled.setFont(u8g2_font_6x10_tf);
  oled.drawStr(0, 9, "Calibration replay");
  oled.drawHLine(0, 12, 128);
  oled.drawStr(0, 24, label);
  snprintf(buf, sizeof(buf), "model: %lu bytes", (unsigned long)blobSize);
  oled.drawStr(0, 35, buf);
  snprintf(buf, sizeof(buf), "records: %lu", (unsigned long)nDone);
  oled.drawStr(0, 46, buf);
  snprintf(buf, sizeof(buf), "%.2f", lastPred);
  oled.drawStr(0, 57, buf);
  if (usPerInf > 0.0f) {
    snprintf(buf, sizeof(buf), "%.1f us", usPerInf);
    oled.drawStr(64, 57, buf);
  }
  oled.sendBuffer();
}

static bool readExact(uint8_t *dst, size_t n, uint32_t timeoutMs) {
  size_t got = 0;
  uint32_t t0 = millis();
  while (got < n) {
    int k = Serial.read(dst + got, n - got);
    if (k > 0) {
      got += k;
      t0 = millis();
    } else if (millis() - t0 > timeoutMs) {
      return false;
    }
  }
  return true;
}

static void upload(uint32_t size, uint32_t crcHost) {
  if (!part || size == 0 || size > part->size) {
    Serial.println("ERR size");
    return;
  }
  if (mapHandle) {
    esp_partition_munmap(mapHandle);
    mapHandle = 0;
    blob = nullptr;
    hdr = nullptr;
  }
  uint32_t span = (size + 4095) & ~4095u;
  if (esp_partition_erase_range(part, 0, span) != ESP_OK) {
    Serial.println("ERR erase");
    return;
  }
  Serial.println("GO");
  uint32_t done = 0;
  while (done < size) {
    uint32_t inPage = 0;
    while (inPage < sizeof(page) && done + inPage < size) {
      uint32_t n = min((uint32_t)1024, min((uint32_t)sizeof(page) - inPage, size - done - inPage));
      if (!readExact(page + inPage, n, 3000)) {
        Serial.println("ERR timeout");
        return;
      }
      inPage += n;
      // The last chunk of a page is acknowledged only after the page is in
      // flash, so that no byte arrives while the flash is being written.
      if (inPage < sizeof(page) && done + inPage < size) Serial.write('k');
    }
    if (esp_partition_write(part, done, page, inPage) != ESP_OK) {
      Serial.println("ERR write");
      return;
    }
    done += inPage;
    Serial.write('k');
  }
  const void *ptr = nullptr;
  if (esp_partition_mmap(part, 0, span, ESP_PARTITION_MMAP_DATA, &ptr, &mapHandle) != ESP_OK) {
    Serial.println("ERR mmap");
    return;
  }
  blob = (const uint8_t *)ptr;
  blobSize = size;
  hdr = (const Header *)blob;
  uint32_t crc = esp_rom_crc32_le(0, blob, size);
  if (crc != crcHost || hdr->magic != 0x424C4143) {
    Serial.printf("ERR crc %08lx\n", (unsigned long)crc);
    hdr = nullptr;
    return;
  }
  nDone = 0;
  usPerInf = 0.0f;
  Serial.printf("OK %08lx\n", (unsigned long)crc);
}

static void handle(char *s) {
  char *e;
  switch (s[0]) {
    case 'I':
      Serial.printf("I chip=%s rev=%d cores=%d cpu_mhz=%lu flash=%lu heap=%lu sketch=%lu model_partition=%lu sdk=%s built=%s\n",
                    ESP.getChipModel(), (int)ESP.getChipRevision(), (int)ESP.getChipCores(),
                    (unsigned long)getCpuFrequencyMhz(), (unsigned long)ESP.getFlashChipSize(),
                    (unsigned long)ESP.getFreeHeap(), (unsigned long)ESP.getSketchSize(),
                    (unsigned long)(part ? part->size : 0), ESP.getSdkVersion(), __DATE__);
      break;
    case 'N':
      strncpy(label, s + 2, sizeof(label) - 1);
      label[sizeof(label) - 1] = 0;
      show();
      Serial.println("OK");
      break;
    case 'U': {
      uint32_t size = strtoul(s + 1, &e, 10);
      uint32_t crc = strtoul(e, &e, 16);
      upload(size, crc);
      break;
    }
    case 'P': {
      if (!hdr) {
        Serial.println("ERR nomodel");
        break;
      }
      float x[3];
      char *q = s + 1;
      for (int i = 0; i < 3; i++) {
        x[i] = hexToFloat(q, &e);
        q = e;
      }
      memcpy(ring[ringPos], x, sizeof(x));
      ringPos++;  // 8-bit counter: wraps at 256
      lastPred = predict(x);
      nDone++;
      Serial.printf("R %08lx\n", (unsigned long)floatBits(lastPred));
      if ((nDone & 127) == 0) show();
      break;
    }
    case 'T': {
      if (!hdr) {
        Serial.println("ERR nomodel");
        break;
      }
      // The model is timed on the last 256 records received (most of a test
      // block), first at 240 MHz and then at 80 MHz.
      uint32_t budget = strtoul(s + 1, &e, 10) * 1000u;
      uint32_t reps[2], tModel[2], tEmpty[2];
      const uint32_t mhz[2] = {240, 80};
      for (int f = 0; f < 2; f++) {
        setCpuFrequencyMhz(mhz[f]);
        volatile float acc = 0.0f;
        reps[f] = 0;
        uint32_t t0 = micros();
        do {
          for (int i = 0; i < 256; i++) acc += predict(ring[i]);
          reps[f] += 256;
        } while (micros() - t0 < budget);
        tModel[f] = micros() - t0;
        acc = 0.0f;
        uint32_t t1 = micros();
        for (uint32_t r = 0; r < reps[f]; r += 256)
          for (int i = 0; i < 256; i++) acc += predict_none(ring[i]);
        tEmpty[f] = micros() - t1;
      }
      setCpuFrequencyMhz(240);
      usPerInf = (float)tModel[0] / (float)reps[0];
      Serial.printf("T %lu %lu %lu %lu %lu %lu\n", (unsigned long)reps[0], (unsigned long)tModel[0],
                    (unsigned long)tEmpty[0], (unsigned long)reps[1], (unsigned long)tModel[1],
                    (unsigned long)tEmpty[1]);
      show();
      break;
    }
    case 'M': {
      if (!hdr) {
        Serial.println("ERR nomodel");
        break;
      }
      uint32_t budget = strtoul(s + 1, &e, 10) * 1000u;
      uint32_t reps[3] = {0, 0, 0}, us[3] = {0, 0, 0};
      uint32_t heapBefore = ESP.getFreeHeap();
      timeModel(budget, &reps[0], &us[0]);
      uint32_t heapAfter = ESP.getFreeHeap();     // equal to heapBefore: inference allocates nothing
      uint32_t largest = ESP.getMaxAllocHeap();
      uint8_t *copy = (blobSize + 8192 <= largest) ? (uint8_t *)malloc(blobSize) : nullptr;
      if (copy) {
        memcpy(copy, blob, blobSize);
        const Header *inFlash = hdr;
        hdr = (const Header *)copy;
        timeModel(budget, &reps[1], &us[1]);
        hdr = inFlash;
        free(copy);
      }
      timeModel(budget, &reps[2], &us[2]);
      Serial.printf("M %lu %lu %lu %d %lu %lu %lu %lu %lu %lu\n", (unsigned long)heapBefore,
                    (unsigned long)heapAfter, (unsigned long)largest, copy ? 1 : 0,
                    (unsigned long)reps[0], (unsigned long)us[0], (unsigned long)reps[1],
                    (unsigned long)us[1], (unsigned long)reps[2], (unsigned long)us[2]);
      break;
    }
    default:
      Serial.println("ERR");
  }
}

void setup() {
  pinMode(21, OUTPUT);
  digitalWrite(21, LOW);
  Serial.setRxBufferSize(8192);
  Serial.begin(460800);
  part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_DATA_SPIFFS, NULL);
  oled.begin();
  show();
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\n') {
      line[lineLen] = 0;
      if (lineLen > 0) handle(line);
      lineLen = 0;
    } else if (ch != '\r' && lineLen < sizeof(line) - 1) {
      line[lineLen++] = ch;
    }
  }
}
