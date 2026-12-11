/*
  wallflower - firmware robot wall follower ESP32, mode Access Point
  ========================================
  ESP32 + driver motor L298N + 3 sensor ultrasonik HC-SR04 (depan, kiri, kanan).

  Robot membuat WiFi sendiri:   SSID "WallFollower"   password "12345678"
  Aplikasi GUI (wallfollower_app.py) tersambung ke  192.168.4.1 : 8080  (TCP, teks per baris).

  Perintah (dari GUI / klien / Serial Monitor 115200, diakhiri Enter):
    SP=15      setpoint jarak dinding [cm] (6..38)
    KP=0.0514  KI=0.0083  KD=0.005      gain PID
    BASE=0.12  kecepatan maju dasar (0..1)
    WALL=R     dinding yang diikuti: L (kiri) / R (kanan)
    RUN=1      jalan;   RUN=0  berhenti
    STOP       berhenti seketika
    GET        balas parameter yang sedang dipakai
    SAVE       simpan parameter ke memori (tetap ada setelah ESP32 mati)
  Balasan: "OK ..." atau "ERR ...".

  Data dikirim tiap 60 ms (satu baris):
    t_ms,depan_cm,kiri_cm,kanan_cm,d_filt_cm,sp_cm,uc,uL,uR,mode
  mode: 0 = PID ikut dinding, 1 = belok (depan terhalang), 2 = dinding hilang (busur), 3 = berhenti

  Logika kontrol sama persis dengan simulator (wf_core.py, kelas Sim):
    sensor -> filter EMA 0,5 -> PID (anti-windup +-0,3, Kd pada pengukuran) -> clamp +-0,6
    -> pemetaan duty dengan dead-zone -> L298N.

  Board: "ESP32 Dev Module" (core esp32 2.x atau 3.x).
*/

#include <WiFi.h>
#include <Preferences.h>

// =====================================================================================
//  PIN  -  UBAH SESUAI WIRING ROBOT KAMU
// =====================================================================================
// Driver motor L298N
const int PIN_ENA = 25;   // PWM motor KIRI   (lepas jumper ENA di L298N)
const int PIN_IN1 = 26;   // arah motor kiri
const int PIN_IN2 = 27;
const int PIN_ENB = 13;   // PWM motor KANAN  (lepas jumper ENB di L298N)
const int PIN_IN3 = 32;   // arah motor kanan
const int PIN_IN4 = 33;

// Sensor HC-SR04.  ECHO keluar 5 V -> WAJIB pembagi tegangan (mis. 1k + 2k) sebelum masuk ESP32.
const int PIN_TRIG_DEPAN = 5;
const int PIN_ECHO_DEPAN = 34;   // GPIO 34/35/36/39 = khusus input, cocok untuk ECHO
const int PIN_TRIG_KIRI  = 18;
const int PIN_ECHO_KIRI  = 35;
const int PIN_TRIG_KANAN = 19;
const int PIN_ECHO_KANAN = 39;

const int PIN_LED = 2;           // LED bawaan: menyala saat GUI tersambung

// Bila robot maju tapi satu roda berputar mundur: ubah 'false' jadi 'true' untuk roda itu (tanpa bongkar kabel).
const bool BALIK_MOTOR_KIRI  = false;
const bool BALIK_MOTOR_KANAN = false;

// =====================================================================================
//  WIFI
// =====================================================================================
const char *WIFI_SSID = "WallFollower";
const char *WIFI_PASS = "12345678";      // minimal 8 karakter
const uint16_t TCP_PORT = 8080;

// =====================================================================================
//  PARAMETER KONTROL  (default = default simulator)
// =====================================================================================
const float TS_S       = 0.060f;   // periode kontrol 60 ms
const float SUDUT_SAMPING_DEG = 59.4f;   // sudut sensor samping terhadap arah depan robot (CAD)
const float MAX_DUTY   = 0.90f;    // profil daya A (7,4 V lewat LM2596 ke L298N)
const float DEAD_DUTY  = 0.25f;    // duty minimum agar motor mulai berputar
const float UMAX       = 0.60f;    // batas keluaran PID
const float ITERM_MAX  = 0.30f;    // anti-windup
const float FRONT_TH   = 15.0f;    // [cm] depan lebih dekat dari ini -> belok di tempat
const float TURN_CMD   = 0.45f;    // perintah roda saat belok di tempat
const float LOST_TH    = 28.0f;    // [cm] jarak samping lebih dari ini -> dinding dianggap hilang
const int   LOST_FWD_N = 18;       // periode maju lurus sebelum membusur (~22 cm pada 0,2 m/s)
const int   TURN_MAX_N = 100;      // batas lama belok (periode)
const unsigned long ECHO_TIMEOUT_US = 15000;   // 15 ms ~ 2,5 m; tidak ada gema -> 200 cm

const int PWM_FREQ = 1000;         // Hz
const int PWM_BITS = 10;           // resolusi 0..1023
const int PWM_MAXV = (1 << PWM_BITS) - 1;

// parameter yang bisa diubah dari GUI
float sp   = 15.0f;
float kp   = 0.0514f;
float ki   = 0.0083f;
float kd   = 0.005f;
float base = 0.12f;                // ~0,20 m/s pada profil daya A
int   wall = -1;                   // +1 = dinding kiri, -1 = dinding kanan
bool  running = false;

// =====================================================================================
//  STATUS
// =====================================================================================
WiFiServer server(TCP_PORT);
WiFiClient client;
Preferences prefs;

float dFilt = 15.0f, fFilt = 100.0f, dPrev = 15.0f, iTerm = 0.0f;
bool  turning = false;
int   turnN = 0, lostN = 0;
float ksens;
unsigned long nextTick = 0;
String rxNet, rxSerial;

// =====================================================================================
//  MOTOR
// =====================================================================================
void pwmSetup(int pin, int ch) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  (void)ch;
  ledcAttach(pin, PWM_FREQ, PWM_BITS);
#else
  ledcSetup(ch, PWM_FREQ, PWM_BITS);
  ledcAttachPin(pin, ch);
#endif
}

void pwmWrite(int pin, int ch, int value) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  (void)ch;
  ledcWrite(pin, value);
#else
  (void)pin;
  ledcWrite(ch, value);
#endif
}

// u (-1..1) -> duty (-MAX_DUTY..MAX_DUTY), sama dengan duty_of() di wf_core.py
float duty(float u) {
  u = constrain(u, -1.0f, 1.0f);
  if (fabsf(u) < 0.02f) return 0.0f;
  float d = DEAD_DUTY + (MAX_DUTY - DEAD_DUTY) * fabsf(u);
  return u > 0 ? d : -d;
}

void setMotor(int en, int ch, int a, int b, float u, bool balik) {
  float d = duty(balik ? -u : u);
  if (d > 0)      { digitalWrite(a, HIGH); digitalWrite(b, LOW);  }
  else if (d < 0) { digitalWrite(a, LOW);  digitalWrite(b, HIGH); }
  else            { digitalWrite(a, LOW);  digitalWrite(b, LOW);  }
  pwmWrite(en, ch, (int)(fabsf(d) * PWM_MAXV + 0.5f));
}

void drive(float uL, float uR) {
  setMotor(PIN_ENA, 0, PIN_IN1, PIN_IN2, uL, BALIK_MOTOR_KIRI);
  setMotor(PIN_ENB, 1, PIN_IN3, PIN_IN4, uR, BALIK_MOTOR_KANAN);
}

void stopRobot() {
  running = false;
  turning = false;
  iTerm = 0.0f;
  lostN = 0;
  drive(0, 0);
}

// =====================================================================================
//  SENSOR
// =====================================================================================
float readCm(int trig, int echo) {
  digitalWrite(trig, LOW);
  delayMicroseconds(2);
  digitalWrite(trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(trig, LOW);
  unsigned long us = pulseIn(echo, HIGH, ECHO_TIMEOUT_US);
  if (us == 0) return 200.0f;                  // tidak ada gema
  float cm = us * 0.0343f / 2.0f;
  return cm < 2.0f ? 2.0f : cm;
}

// =====================================================================================
//  KOMUNIKASI
// =====================================================================================
void reply(const String &s) {
  Serial.println(s);
  if (client && client.connected()) client.print(s + "\n");
}

String paramText() {
  char b[160];
  snprintf(b, sizeof(b), "OK SP=%.1f KP=%.4f KI=%.4f KD=%.4f BASE=%.3f WALL=%c RUN=%d",
           sp, kp, ki, kd, base, wall > 0 ? 'L' : 'R', running ? 1 : 0);
  return String(b);
}

void loadParams() {
  prefs.begin("wf", true);
  sp   = prefs.getFloat("sp", sp);
  kp   = prefs.getFloat("kp", kp);
  ki   = prefs.getFloat("ki", ki);
  kd   = prefs.getFloat("kd", kd);
  base = prefs.getFloat("base", base);
  wall = prefs.getInt("wall", wall);
  prefs.end();
}

void saveParams() {
  prefs.begin("wf", false);
  prefs.putFloat("sp", sp);
  prefs.putFloat("kp", kp);
  prefs.putFloat("ki", ki);
  prefs.putFloat("kd", kd);
  prefs.putFloat("base", base);
  prefs.putInt("wall", wall);
  prefs.end();
}

void handleCommand(String line) {
  line.trim();
  if (line.length() == 0) return;
  String cmd = line, val = "";
  int eq = line.indexOf('=');
  if (eq >= 0) {
    cmd = line.substring(0, eq);
    val = line.substring(eq + 1);
    cmd.trim();
    val.trim();
  }
  cmd.toUpperCase();
  float f = val.toFloat();

  if (cmd == "SP")        { sp = constrain(f, 6.0f, 38.0f);       reply("OK SP=" + String(sp, 1)); }
  else if (cmd == "KP")   { kp = max(f, 0.0f);                     reply("OK KP=" + String(kp, 4)); }
  else if (cmd == "KI")   { ki = max(f, 0.0f);                     reply("OK KI=" + String(ki, 4)); }
  else if (cmd == "KD")   { kd = max(f, 0.0f);                     reply("OK KD=" + String(kd, 4)); }
  else if (cmd == "BASE") { base = constrain(f, 0.0f, 1.0f);       reply("OK BASE=" + String(base, 3)); }
  else if (cmd == "WALL") {
    val.toUpperCase();
    if (val == "L" || val == "R") {
      wall = (val == "L") ? 1 : -1;
      iTerm = 0.0f;
      reply("OK WALL=" + val);
    } else reply("ERR WALL harus L atau R");
  }
  else if (cmd == "RUN") {
    if (val.toInt() == 1) {
      iTerm = 0.0f; turning = false; lostN = 0; dPrev = dFilt;
      running = true;
      reply("OK RUN=1");
    } else {
      stopRobot();
      reply("OK RUN=0");
    }
  }
  else if (cmd == "STOP") { stopRobot(); reply("OK STOP"); }
  else if (cmd == "GET")  { reply(paramText()); }
  else if (cmd == "SAVE") { saveParams(); reply("OK SAVE"); }
  else reply("ERR perintah tidak dikenal: " + cmd);
}

void pollInput(Stream &in, String &buf) {
  while (in.available()) {
    char c = (char)in.read();
    if (c == '\n' || c == '\r') {
      if (buf.length()) handleCommand(buf);
      buf = "";
    } else if (buf.length() < 64) {
      buf += c;
    }
  }
}

void pollNetwork() {
  if (!client || !client.connected()) {
    if (client) {                               // GUI terputus -> robot berhenti demi keamanan
      client.stop();
      if (running) { stopRobot(); Serial.println("GUI disconnected: robot stopped"); }
      digitalWrite(PIN_LED, LOW);
    }
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
    WiFiClient baru = server.accept();
#else
    WiFiClient baru = server.available();
#endif
    if (baru) {
      client = baru;
      client.setNoDelay(true);
      rxNet = "";
      digitalWrite(PIN_LED, HIGH);
      reply("# wallflower siap");
      reply(paramText());
    }
  }
  if (client && client.connected()) pollInput(client, rxNet);
}

// =====================================================================================
//  KONTROL  (satu periode, sama dengan Sim.control() di wf_core.py)
// =====================================================================================
void controlStep() {
  float depan = readCm(PIN_TRIG_DEPAN, PIN_ECHO_DEPAN);
  float kiri  = readCm(PIN_TRIG_KIRI,  PIN_ECHO_KIRI);
  float kanan = readCm(PIN_TRIG_KANAN, PIN_ECHO_KANAN);

  float side = (wall > 0) ? kiri : kanan;
  float d = constrain(side * ksens, 0.0f, 40.0f);     // jarak tegak lurus ke dinding
  dFilt = 0.5f * dFilt + 0.5f * d;
  fFilt = 0.5f * fFilt + 0.5f * depan;

  float uL = 0, uR = 0, uc = 0;
  int mode = 3;

  if (!running) {
    mode = 3;
  } else if (turning || fFilt < FRONT_TH) {
    // depan terhalang: belok di tempat menjauhi dinding sampai depan lega dan dinding terlihat lagi
    if (!turning) { turning = true; turnN = 0; }
    turnN++;
    if ((fFilt > FRONT_TH + 10.0f && dFilt < LOST_TH) || turnN > TURN_MAX_N) turning = false;
    uL = wall * TURN_CMD;
    uR = -wall * TURN_CMD;
    iTerm = 0.0f;
    lostN = 0;
    mode = 1;
  } else if (dFilt > LOST_TH) {
    // tikungan luar: maju lurus dulu, lalu membusur ke arah dinding
    lostN++;
    if (lostN < LOST_FWD_N) {
      uL = uR = base;
    } else {
      float uin = 0.35f * base;
      if (wall > 0) { uL = uin;  uR = base; }
      else          { uL = base; uR = uin;  }
    }
    iTerm = 0.0f;
    mode = 2;
  } else {
    lostN = 0;
    float err = sp - dFilt;                           // err > 0: terlalu dekat dinding
    iTerm = constrain(iTerm + ki * err * TS_S, -ITERM_MAX, ITERM_MAX);
    float dTerm = -kd * (dFilt - dPrev) / TS_S;
    uc = constrain(kp * err + iTerm + dTerm, -UMAX, UMAX);
    float u = uc * wall;
    uL = base + u / 2;
    uR = base - u / 2;
    mode = 0;
  }
  dPrev = dFilt;

  if (running) drive(uL, uR);
  else drive(0, 0);

  char line[120];
  snprintf(line, sizeof(line), "%lu,%.1f,%.1f,%.1f,%.2f,%.1f,%.4f,%.3f,%.3f,%d",
           millis(), depan, kiri, kanan, dFilt, sp, uc, uL, uR, mode);
  if (client && client.connected()) client.print(String(line) + "\n");
}

// =====================================================================================
void setup() {
  Serial.begin(115200);
  pinMode(PIN_IN1, OUTPUT); pinMode(PIN_IN2, OUTPUT);
  pinMode(PIN_IN3, OUTPUT); pinMode(PIN_IN4, OUTPUT);
  pwmSetup(PIN_ENA, 0);
  pwmSetup(PIN_ENB, 1);
  drive(0, 0);

  pinMode(PIN_TRIG_DEPAN, OUTPUT); pinMode(PIN_ECHO_DEPAN, INPUT);
  pinMode(PIN_TRIG_KIRI,  OUTPUT); pinMode(PIN_ECHO_KIRI,  INPUT);
  pinMode(PIN_TRIG_KANAN, OUTPUT); pinMode(PIN_ECHO_KANAN, INPUT);
  pinMode(PIN_LED, OUTPUT); digitalWrite(PIN_LED, LOW);

  ksens = sinf(SUDUT_SAMPING_DEG * PI / 180.0f);
  loadParams();
  dFilt = dPrev = sp;

  WiFi.mode(WIFI_AP);
  WiFi.softAP(WIFI_SSID, WIFI_PASS);
  WiFi.setSleep(false);
  server.begin();
  server.setNoDelay(true);

  Serial.println();
  Serial.print("WiFi \""); Serial.print(WIFI_SSID); Serial.print("\" active, IP ");
  Serial.print(WiFi.softAPIP()); Serial.print(" port "); Serial.println(TCP_PORT);
  Serial.println(paramText());
  nextTick = millis();
}

void loop() {
  pollNetwork();
  pollInput(Serial, rxSerial);
  unsigned long now = millis();
  if ((long)(now - nextTick) >= 0) {
    nextTick += (unsigned long)(TS_S * 1000);
    if ((long)(now - nextTick) > 200) nextTick = now;   // tertinggal jauh -> sinkron ulang
    controlStep();
  }
}
