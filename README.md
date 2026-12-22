# GripRamp

Arduino ADC 기록과 악력계 영상 분석을 위한 데스크톱 앱입니다.

- **권장 환경**은 Windows x64 또는 macOS 15 이상(Apple Silicon)과 Python 3.12입니다.
- `pyproject.toml`이 있는 폴더에서 아래 두 설치 방법 중 하나를 선택하세요. 첫 설치에는 인터넷 연결이 필요합니다.
- 실제 측정에는 통신 규격 3 펌웨어를 설치한 Arduino가 필요합니다. 펌웨어는 별도로 관리합니다.

## uv로 설치하기

uv가 설치되어 있으면 macOS 터미널과 Windows PowerShell에서 같은 명령을 실행합니다. uv가 `.venv`를 만들고 자동으로 사용합니다.

```sh
uv sync --locked --python 3.12
uv run --no-sync grip-analysis --demo
```

데모는 Arduino와 영상 파일 없이 실행됩니다. 데모 창을 닫고 `uv run --no-sync grip-analysis`로 일반 실행합니다.

PyTorch가 필요하면 설치 명령에 `--extra ml`을 추가합니다.

## pip로 설치하기

uv 대신 Python 3.12와 pip를 사용할 때는 운영체제에 맞는 명령을 실행하세요. 가상환경의 실행 파일을 직접 호출하므로 별도 활성화가 필요 없습니다.

### Windows x64 · PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\grip-analysis.exe --demo
```

### macOS · 터미널

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/grip-analysis --demo
```

일반 실행 시 마지막 명령에서 `--demo`를 빼세요. PyTorch까지 설치하려면 같은 가상환경의 Python으로 `-m pip install -e ".[ml]"`을 추가 실행합니다.
