// NovaWalk, microcontroller side. EXPERIMENTAL: not yet tested on a robot.
// Python (on the Linux side) calls step("t0,t1,...,t7") 50 times a second. We move the
// eight servos and answer with the IMU: "ax,ay,az,gx,gy,gz" in m/s^2 and rad/s.
#include <Arduino_RouterBridge.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

#define IMU_BUS Wire1            // the Qwiic connector. Use Wire if your IMU is on the SDA/SCL pins
const uint8_t IMU = 0x6A;        // LSM6DSOX
const uint16_t TICK_MIN = 50, TICK_MAX = 600;     // NovaQ's own safe range
const unsigned long TIMEOUT_MS = 500;             // servos switch off if Python goes quiet

Adafruit_PWMServoDriver pwm(0x40);
unsigned long lastStep = 0;
bool running = false;

void imuWrite(uint8_t reg, uint8_t value) {
  IMU_BUS.beginTransmission(IMU);
  IMU_BUS.write(reg);
  IMU_BUS.write(value);
  IMU_BUS.endTransmission();
}

bool imuRead(uint8_t reg, uint8_t *out, uint8_t n) {
  IMU_BUS.beginTransmission(IMU);
  IMU_BUS.write(reg);
  if (IMU_BUS.endTransmission(false) != 0) return false;
  if (IMU_BUS.requestFrom(IMU, n) != n) return false;
  for (uint8_t i = 0; i < n; i++) out[i] = IMU_BUS.read();
  return true;
}

void servosOff() {
  for (uint8_t ch = 0; ch < 8; ch++) pwm.setPWM(ch, 0, 4096);      // 4096 = fully off
  running = false;
}

String readImu() {
  uint8_t b[12];
  if (!imuRead(0x22, b, 12)) return "error: no IMU";
  String out;
  for (int i = 0; i < 6; i++) {
    int k = (i + 3) % 6;                                            // the chip lists gyro first, we send accel first
    int16_t raw = (int16_t)(b[2 * k + 1] << 8 | b[2 * k]);
    float value = i < 3 ? raw * 0.000122f * 9.80665f : raw * 0.035f * 0.01745329f;
    if (i) out += ",";
    out += String(value, 4);
  }
  return out;
}

String step(String ticks) {
  int from = 0;
  for (uint8_t ch = 0; ch < 8; ch++) {
    int comma = ticks.indexOf(',', from);
    if (comma < 0) comma = ticks.length();
    if (comma <= from) return "error: need 8 numbers";
    pwm.setPWM(ch, 0, constrain(ticks.substring(from, comma).toInt(), TICK_MIN, TICK_MAX));
    from = comma + 1;
  }
  lastStep = millis();
  running = true;
  return readImu();
}

String stop() {
  servosOff();
  return "ok";
}

void setup() {
  Bridge.begin();
  Wire.begin();
  IMU_BUS.begin();
  pwm.begin();
  pwm.setPWMFreq(50);
  servosOff();
  imuWrite(0x12, 0x44);          // do not mix old and new bytes
  imuWrite(0x10, 0x48);          // accelerometer: 104 Hz, +-4 g
  imuWrite(0x11, 0x48);          // gyro: 104 Hz, +-1000 deg/s
  Bridge.provide_safe("step", step);
  Bridge.provide_safe("read_imu", readImu);
  Bridge.provide_safe("stop", stop);
}

void loop() {
  if (running && millis() - lastStep > TIMEOUT_MS) servosOff();
}
