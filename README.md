![kvmon](gif/pagedattention.gif)

# KV Cache Monitor

vLLM으로 LLM을 서빙하는 동안 탐지되는 **모든 GPU**에 대해 아래 항목을 실시간으로 보여주는 대시보드입니다.

- **메모리 구성**: 모델 가중치 / KV Cache (사용 중 · 예약됐지만 미사용) / 그 밖의 메모리 / 여유
- **요청 수**: 초당 들어온 요청, 초당 완료 요청, 처리 중·대기 중 요청
- **GPU 사용률**
- **GPU Read/Write**: 메모리 읽기·쓰기 활동(%)과 PCIe RX/TX 처리량

![dashboard](docs/dashboard.png)

## 구성

```
browser ──:8080──▶ frontend (nginx, 정적 대시보드)
                      │  /api/* → prometheus 프록시
                      ▼
               prometheus :9090  ──2초마다 scrape──▶  serving (config/servers.yml의 서버마다)
                                                       ├─ vLLM OpenAI 서버 :8000 (/v1, /metrics)
                                                       └─ GPU exporter     :9400 (/metrics)
```

| 컨테이너 | 폴더 | 역할 | 포트 |
|---|---|---|---|
| `frontend` | `./frontend` | nginx로 대시보드(HTML/JS) 제공, `/api/*`를 Prometheus로 프록시 | 8080 |
| `serving` | `./serving` | vLLM 서버 + GPU 메모리 exporter | 8000 (vLLM 기본), 9400 (내부) |
| `prometheus` | `./prometheus` | 두 `/metrics`를 2초 간격으로 수집, 7일 보관 | 9090 |

## 요구사항

- NVIDIA GPU + 드라이버
- Docker, Docker Compose v2
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/) (컨테이너에서 GPU 사용)
- `vllm/vllm-openai:v0.33.0` 이미지 (없으면 빌드 시 자동으로 받음, 약 35GB)

## 실행

```bash
cp .env.example .env          # 모델, TP 크기, 포트 등 수정
docker compose up -d --build
docker logs -f kvmon-serving  # "Application startup complete." 가 나오면 준비 완료
```

| 서비스 | 주소 |
|---|---|
| 대시보드 | http://localhost:8080 |
| vLLM API | http://localhost:8000/v1 |
| Prometheus | http://localhost:9090 |

종료:

```bash
docker compose down           # 모델 캐시(hf-cache)와 Prometheus 데이터는 볼륨에 남음
docker compose down -v        # 볼륨까지 삭제
```

### 환경 변수 (`.env`)

| 변수 | 기본값 | 설명 |
|---|---|---|
| `MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | 서빙할 HF 모델 |
| `TENSOR_PARALLEL_SIZE` | `1` | 예: GPU 4개에 모델을 나누려면 `4` |
| `PIPELINE_PARALLEL_SIZE` | `1` | |
| `GPU_MEMORY_UTILIZATION` | `0.85` | vLLM이 쓸 GPU 메모리 비율. 다른 프로세스가 GPU를 쓰고 있으면 낮추세요 |
| `MAX_MODEL_LEN` | `4096` | |
| `VLLM_EXTRA_ARGS` | | `vllm serve`에 그대로 붙는 추가 인자 |
| `HF_TOKEN` | | gated 모델용 |
| `VLLM_HOST_PORT` | `8000` | 호스트 쪽 포트 (컨테이너 내부 포트는 고정) |
| `EXPORTER_HOST_PORT` | `9400` | GPU exporter 호스트 쪽 포트 (다른 호스트의 Prometheus가 가져갈 때) |
| `FRONTEND_HOST_PORT` | `8080` | |
| `PROMETHEUS_HOST_PORT` | `9090` | |

vLLM 버전은 `serving/Dockerfile`의 `VLLM_IMAGE` 인자로 바꿉니다.

### 여러 vLLM 서버 모니터링 (`config/servers.yml`)

대시보드 왼쪽 위의 선택 상자에서 볼 서버를 고릅니다. 처음에는 아무것도 선택되어 있지 않습니다. 목록은 `config/servers.yml`(Prometheus `file_sd` 형식)에 적습니다.

```yaml
- targets: ["serving:8000"]          # 이 compose의 serving 컨테이너
  labels:
    server: local
- targets: ["192.168.10.10:5000"]    # vLLM 주소 (host:port)
  labels:
    server: A                        # 선택 상자에 보일 이름 (생략하면 주소)
- targets: ["192.168.20.10:5000"]
  labels:
    server: B
    __exporter: "192.168.20.10:9500" # exporter 주소. 생략하면 같은 host의 9400
```

- 다른 호스트에서는 `serving` 컨테이너만 띄우면 됩니다: `docker compose up -d serving` (`.env`의 `VLLM_HOST_PORT`, `EXPORTER_HOST_PORT`로 포트 지정).
- 파일을 저장하면 Prometheus가 바로 다시 읽습니다. 재시작할 필요가 없습니다. 단, `config/` 폴더 자체가 지워졌다 다시 생기면(브랜치 전환 등) Prometheus 컨테이너를 다시 만들어야 합니다 (문제 해결 참고).
- 모든 지표에 `server` 레이블이 붙고, 대시보드는 고른 서버의 지표만 조회합니다. 선택 상자에는 이름, 주소, 서빙 중인 모델(응답이 없으면 "응답 없음")이 나옵니다.
- 선택한 서버는 URL(`#server=A`)에 남으므로 새로고침하거나 링크를 공유해도 유지됩니다.

## 대시보드

2초마다 갱신되고, 오른쪽 위에서 시간 범위(5분 / 15분 / 1시간)를 고릅니다. 그래프에 마우스를 올리면 그 시점의 값이 나옵니다.

**상단 (전체)**
- 초당 요청 수, 초당 완료 요청, 처리 중 요청, 대기 중 요청, KV Cache 사용률
- 초당 요청 수 그래프 (들어온 요청 / 완료된 요청)

**GPU별 카드** — 탐지된 GPU 수만큼 생깁니다.
- 메모리 막대: 모델 가중치 · KV Cache 사용 중 · KV Cache 예약·미사용(빗금) · 그 밖 · 여유
- 메모리 추이: 모델 / KV Cache 사용 / 그 밖 (GiB)
- GPU 사용률 (%)
- 메모리 Read/Write 활동 (%)
- PCIe Read/Write: RX(Host→GPU) / TX(GPU→Host)
- vLLM이 쓰는 GPU에는 "vLLM 사용 중", 아닌 GPU에는 "vLLM 미할당" 표시

## 블록 뷰 (PagedAttention)

![blocks](gif/pagedattention.gif)

대시보드 왼쪽 위의 **블록 뷰 →** (또는 http://localhost:8080/blocks.html)에서 vLLM이 KV cache를 실제로 어떻게 블록 단위로 관리하는지 봅니다. 0.5초마다 갱신되며, 캡처할 때는 오른쪽 위 **일시정지**를 누릅니다.

- **물리 블록 격자**: GPU KV cache의 물리 블록 전체를 한 칸씩 그립니다. 사용 중(ref = 1) · 공유(ref ≥ 2) · 캐시됨(free지만 prefix 해시가 남아 재사용 가능) · 빈 블록으로 칠합니다. 마지막 블록처럼 덜 찬 블록은 빈 슬롯 비율만큼 윗부분이 비어 보입니다. 블록에 마우스를 올리면 그 블록을 가진 요청의 블록이 모두 강조됩니다.
- **요청 / Block table**: 요청을 고르면 논리 블록 i → 물리 블록 #id 매핑, 블록별로 채워진 슬롯, ref_cnt를 보여줍니다. 격자에는 논리 순서대로 물리 블록을 잇는 선이 그려집니다.
- **연속 할당이었다면?**: 지금 블록을 가진 요청들이 논문의 기존 방식처럼 요청마다 `max_model_len`만큼 미리 잡았다면 얼마가 필요하고 얼마가 낭비인지, 실제 PagedAttention 사용량과 나란히 비교합니다.
- **copy-on-write**: 엔진이 블록을 복사하면(부분 prefix hit, hybrid 모델) 최근 기록이 나옵니다. 일반 Transformer 모델에서는 블록 공유가 prefix caching의 ref_cnt로만 나타나고 CoW는 일어나지 않습니다.

prefix 공유를 보고 싶으면 공통 prefix를 붙여 부하를 겁니다:

```bash
NUM_PROMPTS=300 REQUEST_RATE=12 MAX_CONCURRENCY=48 ./bench.sh --random-prefix-len 256 --random-range-ratio 0.5
```

**동작 방식**: `serving/kvmon_blocks`는 vLLM general plugin(`vllm.general_plugins` entry point)입니다. EngineCore 프로세스의 `Scheduler` 생성 직후와 `schedule` / `update_from_output` / `finish_requests` 뒤에 끼어들어, 최대 `KVMON_BLOCKS_INTERVAL`(기본 0.25초)마다 `BlockPool.blocks`의 ref_cnt·해시 여부와 요청별 `req_to_blocks`(block table)를 복사합니다. JSON 변환과 파일 쓰기는 별도 스레드가 하고, exporter가 `:9400/blocks`로 내보냅니다. 프론트엔드는 Prometheus의 `gpu` job 주소로 exporter를 찾아 `/blocks/<exporter>` 프록시로 가져옵니다. 블록 수만큼 지표가 늘어나므로 Prometheus에는 넣지 않습니다.

- 블록 26,492개 기준으로 스냅샷 복사 1회에 약 0.6 ms가 걸립니다 (0.25초마다면 스케줄러 시간의 0.3% 미만).
- vLLM 0.33.0 내부 구조에 맞춰 작성했습니다. 버전이 달라 구조가 맞지 않으면 경고만 남기고 꺼지며 엔진에는 영향이 없습니다.
- KV cache 그룹이 여러 개인 hybrid 모델은 0번 그룹의 block table만 보여줍니다. 데이터 병렬(DP)은 0번 엔진만 보여줍니다. TP > 1이면 모든 GPU가 같은 블록 배치를 쓰므로 격자 하나로 충분하며, 바이트 값은 GPU 1장 기준입니다.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `KVMON_BLOCKS` | `1` | `0`이면 플러그인을 끔 |
| `KVMON_BLOCKS_INTERVAL` | `0.25` | 스냅샷 최소 간격(초) |
| `KVMON_BLOCKS_PATH` | `/tmp/kvmon/blocks.json` | 플러그인이 쓰고 exporter가 읽는 파일 |

## 부하 테스트 (`bench.sh`)

실행 중인 `kvmon-serving` 컨테이너 안에서 `vllm bench serve`를 랜덤 프롬프트로 돌립니다. 도는 동안 대시보드에서 요청 수와 KV Cache가 변하는 걸 볼 수 있습니다. 컨테이너 안에서 8000번으로 직접 요청하므로 호스트 포트 설정과 상관없이 동작합니다.

```bash
./bench.sh                                                   # 기본값으로 실행
NUM_PROMPTS=500 REQUEST_RATE=inf MAX_CONCURRENCY=64 ./bench.sh
INPUT_LEN=2048 OUTPUT_LEN=1024 ./bench.sh --ignore-eos       # 뒤 인자는 vllm bench serve로 그대로 전달
```

| 변수 | 기본값 | 설명 |
|---|---|---|
| `NUM_PROMPTS` | `200` | 보낼 요청 수 |
| `REQUEST_RATE` | `10` | 초당 요청 수 (`inf`면 한 번에 모두) |
| `MAX_CONCURRENCY` | `32` | 최대 동시 요청 수 |
| `INPUT_LEN` | `512` | 입력 토큰 수 |
| `OUTPUT_LEN` | `256` | 출력 토큰 수 |

모델 이름은 `.env`의 `MODEL`을 씁니다. 끝나면 처리량, TTFT, TPOT, ITL 요약이 출력됩니다.

## 지표 계산 방법

`serving` 컨테이너에서 `entrypoint.sh`가 vLLM 출력을 `/var/log/vllm/vllm.log`에도 기록하고, `exporter.py`가 1초마다 이 로그와 NVML, vLLM `/metrics`를 읽어 값을 갱신합니다.

| 대시보드 항목 | 출처 |
|---|---|
| 모델 가중치 메모리 | vLLM 로그 `Model loading took X GiB` (rank별) |
| KV Cache 예약 메모리 | vLLM 로그 `Available KV cache memory: X GiB` (rank별) |
| KV Cache 사용 중 | 예약 메모리 × `vllm:kv_cache_usage_perc` |
| 그 밖의 메모리 | NVML 사용 메모리 − 모델 − KV 예약 |
| GPU 사용률 | NVML `utilization.gpu` |
| 메모리 Read/Write 활동 | NVML `utilization.memory` (메모리 읽기·쓰기가 일어난 시간 비율) |
| PCIe Read/Write | NVML PCIe RX/TX 처리량 |
| 초당 들어온 요청 | `rate(kvmon_vllm_requests_received_total[15s])` |
| 초당 완료 요청 | `rate(vllm:request_success_total[15s])` |
| 처리 중 / 대기 중 요청 | `vllm:num_requests_running` / `vllm:num_requests_waiting` |

참고:

- **그 밖의 메모리**에는 CUDA context, CUDA graph, activation 버퍼, 그리고 **같은 GPU를 쓰는 다른 프로세스**의 메모리가 들어갑니다.
- **초당 들어온 요청**: vLLM에는 요청이 *도착할 때* 올라가는 카운터가 없습니다 (`http_*`, `request_success`는 요청이 끝날 때 집계). 그래서 exporter가 `완료(모든 사유) + 처리 중 + 대기 중`을 누적 카운터로 내보내고, 그 증가율을 도착률로 씁니다. 요청은 사라지지 않으므로 이 값은 엔진이 받은 요청 수와 같습니다. 토큰화 중인 아주 짧은 순간의 요청은 빠집니다.
- **GPU ↔ rank 매핑**: `CUDA_DEVICE_ORDER=PCI_BUS_ID`로 NVML과 CUDA의 GPU 번호를 맞추고, vLLM이 앞에서부터 `TP × PP`개의 GPU를 쓴다고 가정합니다. 나머지 GPU의 사용 메모리는 모두 "그 밖"으로 잡힙니다.
- rank별 로그가 rank 0에서만 찍히는 vLLM 버전에서는 GPU마다 나눠 담긴 양이 같으므로 rank 0 값을 다른 GPU에도 씁니다.
- vLLM이 재시작되면 로그 파일이 새로 만들어지고, exporter도 값을 처음부터 다시 읽습니다.

### exporter 지표 (`serving:9400/metrics`)

| 지표 | 설명 |
|---|---|
| `kvmon_gpu_memory_total_bytes` | 전체 GPU 메모리 |
| `kvmon_gpu_memory_used_bytes` | 사용 중인 GPU 메모리 |
| `kvmon_gpu_memory_model_bytes` | 모델 가중치 |
| `kvmon_gpu_memory_kv_cache_allocated_bytes` | KV Cache 예약 |
| `kvmon_gpu_memory_kv_cache_used_bytes` | KV Cache 사용 중 |
| `kvmon_gpu_memory_other_bytes` | 그 밖의 메모리 |
| `kvmon_gpu_utilization_percent` | GPU 사용률 |
| `kvmon_gpu_memory_rw_utilization_percent` | 메모리 Read/Write 활동 |
| `kvmon_gpu_pcie_rx_bytes_per_second` / `..._tx_...` | PCIe 처리량 |
| `kvmon_gpu_vllm_assigned` | vLLM이 쓰는 GPU면 1 |
| `kvmon_vllm_requests_received_total` | 엔진이 받은 누적 요청 수 (GPU 레이블 없음) |

`kvmon_gpu_*`는 모두 `gpu`(번호), `name`, `uuid` 레이블이 붙습니다.

## 문제 해결

| 증상 | 해결 |
|---|---|
| `Bind for ...:8000 failed: port is already allocated` | `.env`에서 `VLLM_HOST_PORT` 등 호스트 포트를 바꾸기 |
| `Free memory on device ... is less than desired GPU memory utilization` | 다른 프로세스가 GPU를 쓰는 중. `GPU_MEMORY_UTILIZATION`을 낮추기 |
| 대시보드에 "GPU 지표가 아직 없습니다" | `docker logs kvmon-serving`에서 `[exporter] N GPU(s) detected`가 찍혔는지, Prometheus Targets(http://localhost:9090/targets)가 UP인지 확인 |
| 모델·KV Cache가 0으로 나옴 | vLLM이 아직 모델을 올리는 중이거나 실패함. `docker logs kvmon-serving`에서 `Model loading took` 줄 확인 |
| PCIe가 "미지원" | 이 환경(예: WSL2)의 NVML이 PCIe 처리량을 지원하지 않음. 다른 항목은 정상 동작 |
| 선택 상자에 서버가 "응답 없음" | 그 호스트에서 vLLM이 떠 있는지, Prometheus 컨테이너에서 그 주소로 접근되는지(방화벽) 확인 |
| 선택 상자에 "목록에 없음"이 나오고 `servers.yml`을 고쳐도 반영이 안 됨 | 브랜치 전환·merge 등으로 `config/` 폴더가 지워졌다 다시 생기면 Prometheus 컨테이너가 옛 폴더를 계속 봅니다. `docker compose up -d --force-recreate prometheus`로 컨테이너를 다시 만들기 |
| `bench.sh` 실행 시 `No such container` | 먼저 `docker compose up -d`로 스택을 띄우기 |
| 블록 뷰에 "블록 스냅샷이 없습니다" | serving 이미지를 다시 빌드했는지(`docker compose up -d --build serving`), `docker logs kvmon-serving`에 `kvmon_blocks: block snapshots ->` 줄이 있는지 확인 |

## 파일 구조

```
.
├── docker-compose.yml
├── .env.example
├── bench.sh                 # vllm bench serve 부하 테스트
├── config/
│   └── servers.yml          # 모니터링할 vLLM 서버 목록
├── frontend/
│   ├── Dockerfile           # nginx:alpine
│   ├── nginx.conf           # :8080, /api/* → prometheus:9090, /blocks/<exporter> → exporter /blocks
│   └── html/                # index.html, app.js, blocks.html, blocks.js, style.css (외부 라이브러리 없음)
├── serving/
│   ├── Dockerfile           # vllm/vllm-openai + nvidia-ml-py, prometheus_client
│   ├── entrypoint.sh        # exporter 백그라운드 실행 + vllm serve (로그 tee)
│   ├── exporter.py          # GPU 메모리 구성 / 사용률 / Read/Write exporter, /blocks
│   └── kvmon_blocks/        # vLLM plugin: block pool / block table 스냅샷
├── prometheus/
│   ├── Dockerfile
│   └── prometheus.yml       # scrape 2s: servers.yml의 vLLM(/metrics) + exporter(:9400)
└── docs/
    └── dashboard.png
```
