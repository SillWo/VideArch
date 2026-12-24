# Разработка VideArch

VideArch — основной репозиторий агентного продукта. Desktop UI, HTTP API, OBS и запись экрана остаются в старом Video-Transcribe. В `services/` перенесены только необходимые ядру модули распознавания, диаризации, моделей и совместимости архивов; внутренние Python-имена сохранены.

## Окружение

Используйте Python 3.13 (минимум 3.12), FFmpeg и ffprobe со сборкой, содержащей libx264 и libopus. Для установки системных зависимостей можно использовать нативные установщики из `.agents/plugins/videarch/`; `-Check` / `--check` только проверяет готовность. Для тестов ядра GPU и веса моделей не нужны.

```bash
git clone https://github.com/SillWo/VideArch.git
cd VideArch
python -m venv .venv
```

Активируйте окружение: PowerShell — `.\.venv\Scripts\Activate.ps1`, Linux — `source .venv/bin/activate`. Все следующие команды выполняются из корня репозитория в этом окружении.

```bash
python -m pip install -e ".[test]"
python -m pytest -q -rs
```

CI выполняет этот набор на Windows и Ubuntu 24.04. Тесты с неподготовленными дополнительными ML-библиотеками или недоступными возможностями ОС явно пропускаются. CPU-тесты и проверка FFmpeg не подтверждают работу конкретного GPU. Модели скачиваются только отдельной явно выбранной операцией настройки.

## Устройство

| Путь | Назначение |
|---|---|
| `video_transcribe/` | Архив, каталог, CLI, MCP, задания и pipeline |
| `video_transcribe/models/` | Профили, адаптеры и подготовка моделей |
| `services/`, `utils/` | Общие runtime-модули, необходимые агентному ядру |
| `.agents/plugins/videarch/` | Исходники Codex-плагина: launcher, установщики и skills |
| `tests/` | Тесты ядра, runtime, упаковки и установки |
| `scripts/` | Сборка плагина и релиза |
| `docs/agent-archive/` | Контракт продукта и настройка архивов |

## Локальная проверка плагина

```bash
python scripts/build_agent_plugin.py
```

Скрипт собирает wheel, помещает его в игнорируемую папку `.agents/plugins/videarch/artifacts/` и создаёт `.runtime/agent-plugin/videarch-plugin.zip`. После изменений Python-ядра пересоберите wheel: установленный плагин использует его, а не незакоммиченные исходники.

При наличии настроенного `rustc` сборка плагина дополнительно собирает нативный селектор кадров для поддерживаемого x86_64 хоста Windows/Linux. Без Rust сборка продолжится с Python-реализацией. Для ручной сборки используйте `python scripts/build_frame_selector.py`; `VIDEARCH_FRAME_TARGETS` принимает Rust target triple через запятую, например `VIDEARCH_FRAME_TARGETS=x86_64-pc-windows-gnu`. Библиотека появится в `.runtime/frame-selector/`. В плагин включаются платформенные DLL/`.so`; standalone wheel остаётся универсальным.

После сборки запустите соответствующий нативный установщик из `.agents/plugins/videarch/`, затем зарегистрируйте локальный marketplace:

```bash
codex plugin marketplace add .
codex plugin add videarch@videarch
```

Переподключите плагин в новом чате. Пользовательская установка описана в README и использует готовый marketplace ZIP из Releases. Простое копирование папки плагина из исходников до сборки не включает Python-ядро.

Запускайте сборки последовательно, включая тесты упаковки. `.runtime/`, `dist/`, wheel, окружения, пользовательские настройки, записи и веса моделей остаются локальными. Тестовые медиа создаются тестами во временных папках.
