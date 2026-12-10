// ESP32-S3 N16R8, LCD 16x2 I2C, MQ-135. On-device training and inference.
#include <Arduino.h>
#include "MoHinhMQ135.h"
#include <Wire.h>
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <LittleFS.h>
#include <LiquidCrystal_I2C.h>
#include <ArduinoJson.h>
#include <atomic>
#include <time.h>
#include "GoogleRoots.h"
#include "LocalForest.h"
#include <Preferences.h>
#include <ctype.h>
#include <esp_system.h>
#include <stddef.h>
const uint32_t SLICE_SECONDS = 600;
const uint32_t GROUP_SECONDS = 1800;
const uint32_t MODEL_INTERVAL_SECONDS = 10;
// Trial threshold selected for this sensor. Units are raw ADC, not ppm.
const uint16_t FAST_ADC_THRESHOLD = 4000;
const uint32_t FAST_CONFIRM_MS = 5000;
const unsigned MIN_GROUP_SAMPLES = 1710;
const uint32_t CHECKPOINT_INTERVAL_MS = 30000;  // save partial window every 30 sec
const char* CHECKPOINT_FILE = "/active10.bin";
const char* CHECKPOINT_TEMP = "/active10.tmp";

const char* WIFI_SSID = "Second";
const char* WIFI_PASS = "10052004";
const char* WEBAPP_URL = "https://script.google.com/macros/s/AKfycbzEIotKjBW9UQE7q3RQTZeMnG-8mc3HyZmeOmhUI_inctlRnB6w7CQNhRzRO3_KEB95/exec";
const char* API_TOKEN = "MQ-135";
const char* DEVICE_ID = "ESP32S3_01";
const char* ENVIRONMENT = "Indoor_01";
// Raise this number to collect a fresh baseline, e.g. after relocating the sensor.
const unsigned BASELINE_VERSION = 1;
// Set true only when GPIO5 controls an appropriate active-buzzer driver.
const bool ENABLE_BUZZER = true;
const bool FORMAT_FS_ON_FAIL = false; // Use true only to initialize a blank data partition.

const int MQ_PIN=4, BUZZER=5, MODE=6, MUTE=7, SDA_PIN=8, SCL_PIN=9;
LiquidCrystal_I2C lcd(0x27,16,2);
SemaphoreHandle_t fsLock;
std::atomic<unsigned> sent{0};
std::atomic<bool> queueDirty{true};
bool flashError=false, muted=false;
int page=0, adc=0;
uint32_t lastEpoch=0;
uint32_t lastCheckpointMs=0;
uint32_t missedSeconds=0;

enum class LiveStatus : uint8_t {
  Waiting, Normal, AdcHigh, ModelAlert, SensorFault
};

// Owned by the sampler task. Keep exactly 1800 actual, consecutive 1 Hz
// readings. Recompute the three 600-reading slot counts in chronological
// order so they remain comparable to the Python training features.
class LiveMonitor {
  uint16_t readings[GROUP_SECONDS]{};
  unsigned next=0, count=0, sinceScore=0;
  bool sampled=false, scored=false;
  uint32_t previousMs=0, runSince=0;
  bool runHigh=false, fastAlarm=false;
  TrangThai rolling=TrangThai::ThieuDuLieu;

  void scoreWindow() {
    uint64_t sum=0, squares=0;
    int saturated[3]{};
    unsigned pos=next;
    for(unsigned i=0; i<GROUP_SECONDS; ++i) {
      const uint16_t value=readings[pos];
      sum+=value;
      squares+=uint64_t(value)*value;
      if(value==4095) ++saturated[i/SLICE_SECONDS];
      pos=(pos+1)%GROUP_SECONDS;
    }
    const double mean=double(sum)/GROUP_SECONDS;
    const double variance=double(squares)/GROUP_SECONDS-mean*mean;
    const double deviation=sqrt(fmax(0.0,variance));
    rolling=phanLoaiMQ135(true,mean,deviation,
                          saturated[0],saturated[1],saturated[2]);
    scored=true;
    sinceScore=0;
    Serial.printf("[CSV SLIDE] mean=%.2f std=%.2f SAT=%d,%d,%d status=%s\n",
        mean,deviation,saturated[0],saturated[1],saturated[2],
        name(modelStatus()));
  }

  LiveStatus modelStatus() const {
    switch(rolling) {
      case TrangThai::TrongNenCSV: return LiveStatus::Normal;
      case TrangThai::LechNenCSV: return LiveStatus::ModelAlert;
      case TrangThai::NghiLoiCamBien: return LiveStatus::SensorFault;
      default: return LiveStatus::Waiting;
    }
  }

public:
  void add(uint16_t value,uint32_t sampleMs) {
    const uint32_t elapsed=sampleMs-previousMs;
    const bool interrupted=!sampled || elapsed<500 || elapsed>1500;
    const bool high=value>=FAST_ADC_THRESHOLD;
    if(interrupted) {
      next=0; count=0; scored=false; sinceScore=0;
      // Pending data cannot establish that a previous alarm has cleared.
      if(rolling==TrangThai::TrongNenCSV) rolling=TrangThai::ThieuDuLieu;
    }
    if(interrupted || high!=runHigh) {
      runHigh=high;
      runSince=sampleMs;
    }
    if(sampleMs-runSince>=FAST_CONFIRM_MS) fastAlarm=runHigh;
    sampled=true;
    previousMs=sampleMs;
    readings[next]=value;
    next=(next+1)%GROUP_SECONDS;
    if(count<GROUP_SECONDS) ++count;
    if(count==GROUP_SECONDS && (!scored || ++sinceScore>=MODEL_INTERVAL_SECONDS))
      scoreWindow();
  }

  LiveStatus status() const {
    if(rolling==TrangThai::NghiLoiCamBien) return LiveStatus::SensorFault;
    if(fastAlarm) return LiveStatus::AdcHigh;
    return modelStatus();
  }

  static bool isAlarm(LiveStatus status) {
    return status==LiveStatus::AdcHigh || status==LiveStatus::ModelAlert
           || status==LiveStatus::SensorFault;
  }

  static const char* name(LiveStatus status) {
    switch(status) {
      case LiveStatus::Normal: return "TRONG_NEN_CSV";
      case LiveStatus::AdcHigh: return "VUOT_NGUONG_ADC";
      case LiveStatus::ModelAlert: return "LECH_NEN_CSV";
      case LiveStatus::SensorFault: return "NGHI_LOI_CAM_BIEN";
      default: return "THIEU_DU_LIEU";
    }
  }
};

LiveMonitor liveMonitor;
std::atomic<LiveStatus> liveStatus{LiveStatus::Waiting};
std::atomic<unsigned> liveAdc{0};
LiveStatus lastSliceLiveStatus=LiveStatus::Waiting;

// ADC sampler and main loop communicate only through the queue. The uploader
// stays on core 0. The ADC task runs on core 1 so LCD/Flash work cannot delay it
// under ordinary load.
struct AdcPacket {
  uint32_t epoch;
  uint16_t value;
  uint32_t sampleMs;
  LiveStatus status;
};
QueueHandle_t adcQueue=nullptr;
std::atomic<uint32_t> queueDrops{0};
std::atomic<uint32_t> samplerLate{0};
std::atomic<uint32_t> samplerTotal{0};
std::atomic<uint32_t> duplicateEpochDrops{0};
std::atomic<uint32_t> backwardClockDrops{0};

void adcSamplerTask(void*) {
  uint32_t lastSampleEpoch=0, priorMs=0;
  bool sampled=false;
  for(;;) {
    const time_t t=time(nullptr);
    const uint32_t sampleMs=millis();
    const bool epochReady=t>=1735689600 && uint32_t(t)>lastSampleEpoch;
    const uint32_t elapsed=sampleMs-priorMs;
    // Prefer UTC-second boundaries for reporting. When the clock has not
    // synchronized (or has stopped advancing), continue local monitoring.
    const bool offlineDue=(!sampled || elapsed>=1000) &&
        (t<1735689600 || (t>=1735689600 && uint32_t(t)<lastSampleEpoch));
    if(epochReady || offlineDue || !sampled || elapsed>=1500) {
      if(sampled && elapsed>1500) ++samplerLate;
      priorMs=sampleMs;
      sampled=true;
      const uint16_t value=uint16_t(analogRead(MQ_PIN));
      liveMonitor.add(value,sampleMs);
      const LiveStatus result=liveMonitor.status();
      liveAdc.store(value);
      liveStatus.store(result);
      ++samplerTotal;
      // Upload only genuine timestamped, unique UTC readings.
      if(epochReady) {
        lastSampleEpoch=uint32_t(t);
        AdcPacket pkt{lastSampleEpoch,value,sampleMs,result};
        if(xQueueSend(adcQueue,&pkt,0)!=pdTRUE) ++queueDrops;
      }
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}

struct Window {
  uint32_t start=0;
  unsigned count=0;
  int low=4095, high=0;
  double mean=0, m2=0;
  // Quality diagnostics, do not change the four trained ML features.
  uint32_t saturated=0, zero=0, gaps=0;
  void add(int x) {
    ++count;
    if (x<low) low=x;
    if (x>high) high=x;
    if (x>=4095) ++saturated;
    if (x==0) ++zero;
    double delta=x-mean;
    mean+=delta/count;
    m2+=delta*(x-mean);
  }
};
Window current;       // Whole 30-minute ML window.
Window currentSlice;  // Independent 10-minute reporting window.

uint32_t baselineIdentityHash() {
  String identity=String(DEVICE_ID)+"/"+ENVIRONMENT+"/"+BASELINE_VERSION;
  uint32_t hash=2166136261u;
  for(size_t i=0;i<identity.length();i++) hash=(hash^uint8_t(identity[i]))*16777619u;
  return hash;
}

// Checkpoint both accumulators and their identity. Use a separate file from
// the former firmware because its checkpoint has no 10-minute statistics.
struct Checkpoint {
  uint32_t magic=0x514D3135;   // "QM15"
  uint32_t version=2;
  uint32_t identity=0;
  Window window{};
  Window slice{};
  uint32_t lastSampleEpoch=0;
  uint32_t checksum=0;
};

uint32_t checksumOf(const struct Checkpoint &c) {
  const uint8_t *p=reinterpret_cast<const uint8_t*>(&c);
  uint32_t h=2166136261u;
  for(size_t i=0; i<offsetof(Checkpoint,checksum); ++i)
    h=(h^p[i])*16777619u;
  return h;
}

// Append CSV-model counters to the legacy checkpoint without changing its layout.
struct CsvSlots {
  uint32_t samples=0;
  int saturated[3]{};
};
CsvSlots csvSlots;
struct CsvCheckpoint {
  Checkpoint core;
  CsvSlots slots;
  uint32_t checksum=0;
};
uint32_t csvChecksum(const struct CsvCheckpoint& c) {
  uint32_t h=2166136261u;
  const uint8_t* bytes=reinterpret_cast<const uint8_t*>(&c);
  for(size_t n=0;n<offsetof(CsvCheckpoint,checksum);++n) h=(h^bytes[n])*16777619u;
  return h;
}

bool writeCheckpoint() {
  if(!current.count) return true;
  CsvCheckpoint record{};
  Checkpoint& c=record.core;
  c.identity=baselineIdentityHash();
  c.window=current;
  c.slice=currentSlice;
  c.lastSampleEpoch=lastEpoch;
  c.checksum=checksumOf(c);
  if(xSemaphoreTake(fsLock,pdMS_TO_TICKS(100))!=pdTRUE) return false;
  File f=LittleFS.open(CHECKPOINT_TEMP,FILE_WRITE);
  bool ok=false;
  if(f) {
    record.slots=csvSlots;
    record.checksum=csvChecksum(record);
    ok=f.write(reinterpret_cast<const uint8_t*>(&record),sizeof(record))==sizeof(record);
    f.close();
    if(ok) ok=LittleFS.rename(CHECKPOINT_TEMP,CHECKPOINT_FILE);
  }
  xSemaphoreGive(fsLock);
  return ok;
}

void restoreCheckpoint() {
  if(xSemaphoreTake(fsLock,pdMS_TO_TICKS(1000))!=pdTRUE) return;
  File f=LittleFS.open(CHECKPOINT_FILE,FILE_READ);
  Checkpoint c;
  bool found=bool(f);
  bool ok=false;
  if(f) {
    if(f.size()==sizeof(CsvCheckpoint)) {
      CsvCheckpoint record{};
      ok=f.readBytes(reinterpret_cast<char*>(&record),sizeof(record))==sizeof(record)
         && record.checksum==csvChecksum(record);
      if(ok) { c=record.core; csvSlots=record.slots; }
    } else {
      // Older records contain no per-slot counters. Resume the original ML
      // window and wait for a complete new window before scoring the CSV model.
      ok=f.size()==sizeof(c) && f.readBytes(reinterpret_cast<char*>(&c),sizeof(c))==sizeof(c);
    }
    f.close();
    ok=ok && c.magic==0x514D3135 && c.version==2 &&
           c.identity==baselineIdentityHash() &&
           c.window.count>0 && c.window.count<=GROUP_SECONDS &&
           c.slice.count>0 && c.slice.count<=SLICE_SECONDS &&
           c.slice.count<=c.window.count &&
           c.window.start>=1735689600 && c.window.start%GROUP_SECONDS==0 &&
           c.slice.start%SLICE_SECONDS==0 &&
           c.slice.start-c.slice.start%GROUP_SECONDS==c.window.start &&
           c.lastSampleEpoch>=c.slice.start &&
           c.lastSampleEpoch<c.slice.start+SLICE_SECONDS &&
           c.checksum==checksumOf(c);
  }
  xSemaphoreGive(fsLock);
  if(ok) {
    current=c.window;
    currentSlice=c.slice;
    lastEpoch=c.lastSampleEpoch;
    Serial.printf("[RESTORE] Window=%lu, samples=%u, last=%lu\n",
       (unsigned long)current.start,current.count,(unsigned long)lastEpoch);
  } else if(found) {
    csvSlots=CsvSlots{};
    Serial.println("[RESTORE] Invalid checkpoint, ignored; check LittleFS");
  }
}

// NVS atomically commits the small baseline (48 rows); deterministic trees are
// rebuilt on every boot. Keep the data separate for each device / room / version.
Preferences prefs;
mq::Forest forest;
struct Baseline {
  uint32_t schema=1, count=0, last=0;
  mq::Features rows[mq::BaselineSize]{};
};
Baseline baseline;
const char* lastResult="LEARN";
LiveStatus currentLiveStatus=LiveStatus::Waiting;

bool alarmActive() {
  return LiveMonitor::isAlarm(currentLiveStatus);
}

void refreshAlarm() {
  const LiveStatus result=liveStatus.load();
  if(result!=currentLiveStatus) {
    const bool wasAlarm=alarmActive();
    currentLiveStatus=result;
    if(!alarmActive() || !wasAlarm) muted=false;
    Serial.printf("[ALARM] %s ADC=%u\n",LiveMonitor::name(result),liveAdc.load());
    digitalWrite(BUZZER,ENABLE_BUZZER && alarmActive() && !muted ? HIGH : LOW);
  }
}

TrangThai csvGroupResult() {
  return phanLoaiMQ135(current.count==GROUP_SECONDS && csvSlots.samples==GROUP_SECONDS,
      current.mean,sqrt(current.m2/current.count),
      csvSlots.saturated[0],csvSlots.saturated[1],csvSlots.saturated[2]);
}

bool openBaseline() {
  uint32_t hash=baselineIdentityHash();
  char ns[16];
  snprintf(ns,sizeof(ns),"mqf1%08lx",(unsigned long)hash);
  if(!prefs.begin(ns,false)) return false;
  if(!prefs.isKey("baseline")) return true;
  if(prefs.getBytesLength("baseline")!=sizeof(baseline) ||
     prefs.getBytes("baseline",&baseline,sizeof(baseline))!=sizeof(baseline) ||
     baseline.schema!=1 || baseline.count>mq::BaselineSize) return false;
  if(baseline.count==mq::BaselineSize) {
    forest.fit(baseline.rows);
    lastResult=forest.usable()?"READY":"FLAT";
  }
  return true;
}

bool classifyWindow(JsonDocument& d) {
  mq::Features x={{float(current.mean),float(current.low),float(current.high),
                   float(sqrt(current.m2/current.count))}};
  d["modelVersion"]=BASELINE_VERSION;
  if(current.count<MIN_GROUP_SAMPLES) {
    lastResult="SHORT";
  } else if(current.start==baseline.last) {
    // Repeat after a file-write retry: this window was committed to NVS already.
    lastResult="LEARN";
  } else if(current.start<baseline.last) {
    lastResult="CLOCK";
  } else if(baseline.count<mq::BaselineSize) {
    const uint32_t previous=baseline.last;
    baseline.rows[baseline.count++]=x;
    baseline.last=current.start;
    if(prefs.putBytes("baseline",&baseline,sizeof(baseline))!=sizeof(baseline)) {
      --baseline.count; baseline.last=previous;
      return false;
    }
    if(baseline.count==mq::BaselineSize) forest.fit(baseline.rows);
    lastResult="LEARN";
  } else if(!forest.usable()) {
    lastResult="FLAT";
  } else {
    float score=forest.score(x);
    d["ifScore"]=score;
    d["ifThreshold"]=forest.threshold();
    lastResult=score>forest.threshold()?"ALERT":"OK";
  }
  d["ml"]=lastResult;
  d["trainedWindows"]=baseline.count;
  return true;
}

void lcdRow(int row, String s) {
  s.remove(16);
  while(s.length()<16) s+=' ';
  lcd.setCursor(0,row);
  lcd.print(s);
}

// Each upload contains one non-overlapping 10-minute slice. The closing
// slice also carries the original 30-minute ML result and group statistics.
bool saveSlice(bool closesGroup) {
  if(!currentSlice.count) return true;
  const String path=String("/s_")+currentSlice.start+".json";
  if(xSemaphoreTake(fsLock,pdMS_TO_TICKS(500))!=pdTRUE) return false;
  if(LittleFS.exists(path)) {
    xSemaphoreGive(fsLock);
    queueDirty=true;
    return true;
  }
  xSemaphoreGive(fsLock);

  JsonDocument d;
  d["device"]=DEVICE_ID;
  d["environment"]=ENVIRONMENT;
  d["windowSeconds"]=SLICE_SECONDS;
  d["start"]=currentSlice.start;
  d["count"]=currentSlice.count;
  d["min"]=currentSlice.low;
  d["max"]=currentSlice.high;
  d["mean"]=currentSlice.mean;
  d["std"]=sqrt(currentSlice.m2/currentSlice.count);
  d["satCount"]=currentSlice.saturated;
  d["zeroCount"]=currentSlice.zero;
  d["gapSeconds"]=currentSlice.gaps;
  d["groupStart"]=current.start;
  d["groupFinal"]=closesGroup;
  d["modelVersion"]=BASELINE_VERSION;
  d["trainedWindows"]=baseline.count;
  d["ml"]="COLLECT";
  // Status at the final ADC sample of this 10-minute reporting slice.
  d["liveStatus"]=LiveMonitor::name(lastSliceLiveStatus);

  if(closesGroup) {
    if(!classifyWindow(d)) return false;
    JsonObject group=d["group"].to<JsonObject>();
    group["count"]=current.count;
    group["min"]=current.low;
    group["max"]=current.high;
    group["mean"]=current.mean;
    const double stdADC=sqrt(current.m2/current.count);
    group["std"]=stdADC;
    // Each accepted sample has a unique UTC second within this group.
    const TrangThai csvResult=csvGroupResult();
    const char* csvStatus="THIEU_DU_LIEU";
    switch(csvResult) {
      case TrangThai::TrongNenCSV: csvStatus="TRONG_NEN_CSV"; break;
      case TrangThai::LechNenCSV: csvStatus="LECH_NEN_CSV"; break;
      case TrangThai::NghiLoiCamBien: csvStatus="NGHI_LOI_CAM_BIEN"; break;
      case TrangThai::ThieuDuLieu: break;
    }
    d["csvStatus"]=csvStatus;
  }

  String body;
  serializeJson(d,body);
  if(xSemaphoreTake(fsLock,pdMS_TO_TICKS(500))!=pdTRUE) return false;
  File f=LittleFS.open("/slice.tmp",FILE_WRITE);
  bool ok=false;
  if(f) {
    ok=f.print(body)==body.length();
    f.close();
    if(ok) ok=LittleFS.rename("/slice.tmp",path);
  }
  xSemaphoreGive(fsLock);
  if(ok) {
    queueDirty=true;
    Serial.printf("[10MIN] Start=%lu N=%u/600 slot=%u/3 groupN=%u/1800 final=%d\n",
        (unsigned long)currentSlice.start,currentSlice.count,
        unsigned((currentSlice.start-current.start)/SLICE_SECONDS+1),
        current.count,closesGroup);
    if(closesGroup) {
      Serial.printf("[CSV 30MIN] %s | SAT=%d,%d,%d\n",
          d["csvStatus"].as<const char*>(),csvSlots.saturated[0],
          csvSlots.saturated[1],csvSlots.saturated[2]);
      Serial.printf("[ML 30MIN] result=%s trained=%lu/48\n",
          lastResult,(unsigned long)baseline.count);

    }
  }
  return ok;
}

int queuePriority(const String& path) {
  if(path.startsWith("/s_")) return 0;
  if(path.startsWith("/w_")) return 1;
  if(path.startsWith("/p_")) return 2;
  return 3;
}

String readOldest(String &body) {
  String path;
  xSemaphoreTake(fsLock,portMAX_DELAY);
  File root=LittleFS.open("/");
  if(root) {
    File f=root.openNextFile();
    while(f) {
      String name=f.name();
      if (!name.startsWith("/")) name="/"+name;
      // New 10-minute data takes priority over queued rows from old firmware.
      const int priority=queuePriority(name);
      if(priority<3 && name.endsWith(".json") &&
         (!path.length() || priority<queuePriority(path) ||
          (priority==queuePriority(path) && name<path))) path=name;
      f.close();
      f=root.openNextFile();
    }
    root.close();
  }
  if(path.length()) {
    File f=LittleFS.open(path,FILE_READ);
    if(f) { body=f.readString(); f.close(); }
  }
  xSemaphoreGive(fsLock);
  return path;
}

bool upload(const String &body) {
  JsonDocument d;
  if (deserializeJson(d,body)) {
    Serial.println("[UPLOAD FAIL] Invalid JSON in Flash; manual inspection required");
    return false;
  }
  const String id=String(d["device"].as<const char*>())+"_"+d["start"].as<uint32_t>();
  d["token"]=API_TOKEN;
  String payload, response;
  serializeJson(d,payload);
  WiFiClientSecure client;
  client.setCACert(GOOGLE_ROOTS);
  HTTPClient http;
  if (!http.begin(client,WEBAPP_URL)) {
    Serial.println("[UPLOAD FAIL] Cannot begin HTTPS connection");
    return false;
  }
  http.setTimeout(12000);
  const char* keys[]={"Location"};
  http.collectHeaders(keys,1);
  http.addHeader("Content-Type","application/json");
  int status=http.POST(payload);
  String location=http.header("Location");
  Serial.printf("[HTTP] POST=%d redirect=%d\n", status, location.length()>0);
  if(status<0) Serial.printf("[HTTP ERR] %s\n", http.errorToString(status).c_str());
  if(status==200) response=http.getString();
  http.end();
  if ((status==302 || status==303) && location.startsWith("https://script.googleusercontent.com/")) {
    if (!http.begin(client,location)) {
      Serial.println("[UPLOAD FAIL] Cannot follow Google redirect");
      return false;
    }
    http.setTimeout(12000);
    status=http.GET();
    Serial.printf("[HTTP] REDIRECT GET=%d\n",status);
    if(status<0) Serial.printf("[HTTP ERR] %s\n", http.errorToString(status).c_str());
    if(status==200) response=http.getString();
    http.end();
  }
  JsonDocument ack;
  if(status!=200 || deserializeJson(ack,response)) {
    Serial.printf("[UPLOAD FAIL] HTTP=%d response_len=%u; kept in Flash\n",status,(unsigned)response.length());
    if(response.length()) Serial.printf("[SERVER REPLY] %.160s\n",response.c_str());
    return false;
  }
  if(!ack["ok"].as<bool>() || ack["id"].as<String>()!=id) {
    const String serverError=ack["error"].as<String>();
    const String replyId=ack["id"].as<String>();
    Serial.printf("[UPLOAD REJECTED] reason=%s idMatch=%d; kept in Flash\n",
      serverError.c_str(), replyId==id);
    return false;
  }
  return true;
}

void uploader(void*) {
  for(;;) {
    if(WiFi.status()==WL_CONNECTED && time(nullptr)>=1735689600 && queueDirty.exchange(false)) {
      String body;
      String path=readOldest(body);
      if(path.length()) {
        Serial.printf("[UPLOAD TRY] %s\n",path.c_str());
        if(upload(body)) {
          Serial.printf("[UPLOAD OK] %s\n",path.c_str());
          xSemaphoreTake(fsLock,portMAX_DELAY);
          if(LittleFS.remove(path)) ++sent;
          xSemaphoreGive(fsLock);
        } else {
          Serial.printf("[UPLOAD RETRY] %s; data stays in Flash\n",path.c_str());
          vTaskDelay(pdMS_TO_TICKS(20000));
        }
        queueDirty=true;
      }
    }
    vTaskDelay(pdMS_TO_TICKS(1000));
  }
}

// Return false only when saving the previous window failed. The caller retains
// this packet and retries it: it will not be silently discarded while the
// LittleFS mutex/temporary file is unavailable.
bool consumePacket(const struct AdcPacket& pkt) {
  if(lastEpoch && pkt.epoch<=lastEpoch) {
    if(pkt.epoch==lastEpoch) ++duplicateEpochDrops;
    else ++backwardClockDrops;
    if(pkt.epoch<lastEpoch) {
      static uint32_t lastClockWarning=0;
      if(millis()-lastClockWarning>10000) {
        lastClockWarning=millis();
        Serial.printf("[CLOCK] packet=%lu <= last=%lu; waiting for synchronized time\n",
          (unsigned long)pkt.epoch,(unsigned long)lastEpoch);
      }
    }
    return true; // no duplicate sample for the same UTC second
  }
  const uint32_t start=pkt.epoch-pkt.epoch%GROUP_SECONDS;
  const uint32_t sliceStart=pkt.epoch-pkt.epoch%SLICE_SECONDS;
  const bool newSlice=!currentSlice.count || currentSlice.start!=sliceStart;
  if(currentSlice.count && newSlice) {
    // Persist the complete closing slice before committing its upload record.
    if(!writeCheckpoint()) { flashError=true; return false; }
    const bool closesGroup=current.start!=start;
    if(!saveSlice(closesGroup)) {
      flashError=true;
      return false;
    }
    currentSlice=Window{};
    if(closesGroup) { current=Window{}; csvSlots=CsvSlots{}; }
  }
  if(current.count && lastEpoch && pkt.epoch>lastEpoch+1) {
    const uint32_t lost=pkt.epoch-lastEpoch-1;
    current.gaps+=lost;
    if(currentSlice.count) currentSlice.gaps+=lost;
    missedSeconds+=lost;
    Serial.printf("[GAP] %lu missing UTC seconds in group=%lu\n",
        (unsigned long)lost,(unsigned long)start);
  }
  adc=pkt.value;
  current.start=start;
  currentSlice.start=sliceStart;
  const unsigned slot=(sliceStart-start)/SLICE_SECONDS;
  ++csvSlots.samples;
  if(pkt.value>=4095) ++csvSlots.saturated[slot];
  current.add(pkt.value);
  currentSlice.add(pkt.value);
  lastSliceLiveStatus=pkt.status;
  lastEpoch=pkt.epoch;
  flashError=false;
  // Replace the previous checkpoint atomically after each reporting boundary.
  // Never clear the 30-minute accumulator when merely closing a 10-minute slice.
  if(newSlice || pkt.sampleMs-lastCheckpointMs>=CHECKPOINT_INTERVAL_MS) {
    if(writeCheckpoint()) lastCheckpointMs=pkt.sampleMs;
    else Serial.println("[CHECKPOINT] Save failed - retry in later samples");
  }
  if(currentSlice.count==1 || currentSlice.count%60==0) {
    Serial.printf("[SAMPLE] N10=%u N30=%u ADC=%d Mean10=%.1f SAT10=%lu ZERO10=%lu GAPS10=%lu "
        "TAKEN=%lu Q=%u QDROP=%lu LATE=%lu DUP=%lu CLOCKBACK=%lu WiFi=%d\n",
        currentSlice.count,current.count,adc,currentSlice.mean,
        (unsigned long)currentSlice.saturated,(unsigned long)currentSlice.zero,
        (unsigned long)currentSlice.gaps,(unsigned long)samplerTotal.load(),
        (unsigned)uxQueueMessagesWaiting(adcQueue),
        (unsigned long)queueDrops.load(),(unsigned long)samplerLate.load(),
        (unsigned long)duplicateEpochDrops.load(),(unsigned long)backwardClockDrops.load(),(int)WiFi.status());
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(250);
  Serial.printf("[BOOT] Reset reason=%d; uptime-ms=%lu\n",
      (int)esp_reset_reason(),(unsigned long)millis());
  pinMode(BUZZER,OUTPUT); digitalWrite(BUZZER,LOW);
  pinMode(MODE,INPUT_PULLUP); pinMode(MUTE,INPUT_PULLUP);
  analogReadResolution(12);
  analogSetPinAttenuation(MQ_PIN,ADC_11db);
  Wire.begin(SDA_PIN,SCL_PIN); lcd.init(); lcd.backlight();
  fsLock=xSemaphoreCreateMutex();
  adcQueue=xQueueCreate(256,sizeof(AdcPacket));
  if(!fsLock || !adcQueue || !LittleFS.begin(FORMAT_FS_ON_FAIL)) {
    lcdRow(0,"FS / queue error");
    Serial.println("[ERROR] File system or queue initialization failed");
    for(;;) delay(1000);
  }
  if(!openBaseline()) {
    lcdRow(0,"Baseline error"); Serial.println("Check NVS / baseline version");
    for(;;) delay(1000);
  }
  restoreCheckpoint();
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true); WiFi.begin(WIFI_SSID,WIFI_PASS);
  configTime(0,0,"pool.ntp.org","time.google.com");
  if(xTaskCreatePinnedToCore(uploader,"send",16384,nullptr,1,nullptr,0)!=pdPASS) {
    lcdRow(0,"Upload task err"); for(;;) delay(1000);
  }
  // IMPORTANT: this high-priority task NEVER accesses the LCD or LittleFS.
  if(xTaskCreatePinnedToCore(adcSamplerTask,"adc_1hz",4096,nullptr,3,nullptr,1)!=pdPASS) {
    lcdRow(0,"ADC task error"); for(;;) delay(1000);
  }
}

void loop() {
  static uint32_t lastMode=0,lastMute=0,lastDisplay=0,lastStatus=0;
  static bool prevMode=HIGH,prevMute=HIGH;
  static bool havePending=false;
  static AdcPacket pending{};
  const uint32_t ms=millis();
  refreshAlarm();
  const bool m=digitalRead(MODE), u=digitalRead(MUTE);
  if(!m && prevMode && ms-lastMode>200) {page=1-page;lastMode=ms;}
  if(!u && prevMute && ms-lastMute>200 && alarmActive()) {
    muted=true;
    digitalWrite(BUZZER,LOW);
    lastMute=ms;
  }
  prevMode=m; prevMute=u;

  // Process queued physical measurements in timestamp order.
  // Retain pending sample until the previous window is saved successfully.
  unsigned processed=0;
  while(processed<32) {
    if(!havePending) {
      if(xQueueReceive(adcQueue,&pending,0)!=pdTRUE) break;
      havePending=true;
    }
    if(!consumePacket(pending)) break;
    havePending=false;
    ++processed;
  }

  const time_t now=time(nullptr);
  if(ms-lastDisplay>=500) {
    lastDisplay=ms;
    const unsigned displayedAdc=liveAdc.load();
    if(alarmActive()) {
      lcdRow(0,String(displayedAdc)+" "+(currentLiveStatus==LiveStatus::SensorFault
                              ? "NGHI LOI" : "BAT THUONG"));
    } else if(flashError) {
      lcdRow(0,"LOI LUU DU LIEU");
    } else if(page==1 && now>=1735689600) {
      lcdRow(0,"TB10:"+String(currentSlice.mean,1));
    } else {
      lcdRow(0,String(displayedAdc)+" "+(currentLiveStatus==LiveStatus::Normal
                              ? "BINH THUONG" : "CHO DU MAU"));
    }

    // Vietnam (UTC+7) is used only for display; sampling and uploads stay UTC.
    char clockText[17]{};
    const time_t vietnamTime=now+7*3600;
    struct tm dateTime{};
    if(now>=1735689600 && gmtime_r(&vietnamTime,&dateTime) &&
       strftime(clockText,sizeof(clockText),"%d/%m/%Y %H:%M",&dateTime)>0) {
      lcdRow(1,clockText);
    } else {
      lcdRow(1,"--/--/---- --:--");
    }
  }
  if(ms-lastStatus>=10000) {
    lastStatus=ms;
    Serial.printf("[HEALTH] N10=%u N30=%u queue=%u missing=%lu dropped=%lu late=%lu "
       "dup=%lu clockBack=%lu WiFi=%d uptime=%lu s\n",
       currentSlice.count,current.count,(unsigned)uxQueueMessagesWaiting(adcQueue),
       (unsigned long)missedSeconds,(unsigned long)queueDrops.load(),
       (unsigned long)samplerLate.load(),
       (unsigned long)duplicateEpochDrops.load(),
       (unsigned long)backwardClockDrops.load(),
       (int)WiFi.status(),(unsigned long)(ms/1000));
  }
  delay(5);
}
