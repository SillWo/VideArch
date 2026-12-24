# VideArch

Локальный архив созвонов для Codex через MCP: транскрибация, кадры из видео и поиск по встречам с таймкодами исходных высказываний. Python-ядро и CLI можно использовать с другими агентами.

VideArch поддерживает одну встречу, записанную несколькими упорядоченными файлами. При неоднозначной группировке агент сначала проверяет файлы, затем может подготовить их приватно, не добавляя черновики в каталог. Вопросы о подготовке групп и отдельных записей описаны в skill `add-recording`.

## Установка

1. В [Releases](https://github.com/SillWo/VideArch/releases/latest) скачайте `videarch-marketplace-<версия>.zip` и распакуйте в постоянную папку.
2. Откройте терминал в распакованной папке и запустите установщик.

Windows, PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .agents/plugins/videarch/install.ps1
```

Linux:

```bash
bash .agents/plugins/videarch/install.sh
```

Установщик проверит Python 3.12+ с `venv`, FFmpeg, ffprobe и кодеки. Недостающие компоненты установит через WinGet либо apt/dnf/pacman; менеджер пакетов может запросить права администратора. Затем подготовит отдельное Python-окружение плагина. Веса моделей на этом этапе не скачиваются.

3. Если установщик установил новые системные зависимости или изменил `PATH`, полностью перезапустите Codex. Если зависимости были переиспользованы, перезапуск не нужен. Из той же папки добавьте marketplace и плагин; команда `codex` должна быть доступна в `PATH`:

```bash
codex plugin marketplace add .
codex plugin add videarch@videarch
```

4. Откройте локальный чат нужного проекта. Где Codex поддерживает onboarding плагинов, выберите предложенную настройку VideArch; иначе попросите: «Настрой VideArch для этого проекта». Локальный stdio-сервер и архив должны быть доступны на этом компьютере; установка плагина не предоставляет доступ из веб-, мобильных или облачных чатов.

## Обновление

При запуске плагин проверяет GitHub Releases и может сообщить о новой версии и показать список изменений. После успешной проверки результат кэшируется на 24 часа. При ошибке проверка повторится при следующем запуске, если с последней попытки прошло не менее 15 минут. Проверка не запускается по повторяющемуся таймеру. Установка и откат выполняются только по вашей явной просьбе. Вы можете попросить:

- «Проверь обновления VideArch» — проверить доступность версии и прочитать изменения.
- «Обнови VideArch» — установить найденную версию. После установки переподключите плагин или перезапустите Codex.
- «Откати обновление VideArch» — вернуться к предыдущему runtime, если он ещё сохранён.

Уведомление также доступно при запросе `archive_setup_status`. Проверка отправляет только запрос к GitHub, без данных архива, и ничего не устанавливает. `VT_UPDATE_CHECK=0` отключает проверку при запуске.

Для первого перехода с версии 0.5.0 или более ранней скачайте из [Releases](https://github.com/SillWo/VideArch/releases/latest) `videarch-marketplace-<версия>.zip` версии 0.6.0 или новее и распакуйте его в новую постоянную папку. Перед переходом закройте активные сессии Codex, использующие VideArch. Команды запускайте во внешнем терминале из новой папки распаковки. Сохраните старую папку и runtime до успешной проверки новой установки.

Windows, PowerShell из корня распаковки:

```powershell
powershell -ExecutionPolicy Bypass -File .agents/plugins/videarch/install.ps1
if ($LASTEXITCODE -ne 0) { throw "VideArch native installer failed" }
codex plugin marketplace remove videarch
if ($LASTEXITCODE -ne 0) { throw "Could not remove old VideArch marketplace" }
codex plugin marketplace add .
if ($LASTEXITCODE -ne 0) { throw "Could not add new VideArch marketplace" }
codex plugin add videarch@videarch
if ($LASTEXITCODE -ne 0) { throw "Could not install VideArch plugin" }
codex plugin list --marketplace videarch --json
if ($LASTEXITCODE -ne 0) { throw "Could not verify VideArch plugin" }
```

Linux, Bash из корня распаковки:

```bash
bash ./.agents/plugins/videarch/install.sh && \
codex plugin marketplace remove videarch && \
codex plugin marketplace add . && \
codex plugin add videarch@videarch && \
codex plugin list --marketplace videarch --json
```

В JSON от `codex plugin list --marketplace videarch --json` проверьте, что установлена ожидаемая версия и `enabled` равно `true`. Если любая команда завершается ошибкой, остановитесь. Сохраните папку со старой версией и её окружение Python. Команда `codex plugin marketplace remove` отменяет регистрацию marketplace в Codex. После проверки переподключите плагин или перезапустите Codex.

Предыдущая папка плагина и её окружение Python сохраняются до завершения перехода. Если возникла проблема во время первого ручного перехода, откройте старую папку. Если новая регистрация marketplace ещё есть, удалите её командой `codex plugin marketplace remove videarch`, затем из старой папки выполните `codex plugin marketplace add .` и `codex plugin add videarch@videarch`. После обновления через инструмент попросите «Откати обновление VideArch», пока предыдущая папка и окружение сохранены. Если при запрошенном откате прежнее окружение отсутствует, текущая установка останется на месте, а Codex предложит вручную переустановить прежний выпуск. Git-команды для обновления не используются. Обновление сохраняет настройки, архивы и веса моделей. Модели и системные зависимости настраиваются отдельно.

## Модели и архивы

GigaAM v4 E2E CTC — единственная ASR-модель; она распознаёт русскую и английскую речь и возвращает пунктуацию с регистром. Nemotron и WeSpeaker выполняют диаризацию по умолчанию, E5 обеспечивает семантический поиск. WeSpeaker можно отключить только явно через `roles.diarization.wespeaker_enabled=false`. Отдельная модель Kontur используется только при явной настройке пунктуации. Перед загрузкой агент объясняет выбранные модели. После он сообщает, что скачано, переиспользовано или требует настройки.

Для подготовки моделей используйте профили `gigaam`, `nemotron`, `wespeaker` и `e5`. Настройка ASR профиля не требуется. Путь к WeSpeaker задаётся `roles.diarization.wespeaker_model`, а Python для его runtime — `roles.diarization.wespeaker_runtime_python`.

Подготовка GigaAM требует доступного отдельного Python 3.11 или 3.12 сверх основного Python приложения. Используется DirectML на Windows и CUDA на Linux. GPU запрашивается по умолчанию. CPU inference требует отдельного согласия; backend автоматически не переключается. Модели и runtime подготавливаются только по явному запросу, без автоматической загрузки. Запись обрабатывается фрагментами по 30 секунд, поэтому на границах фрагментов возможны ошибки распознавания.

Архив привязывается к проекту; обычные чаты используют общий личный архив. [Настройка и восстановление](docs/agent-archive/SETUP.md).

## Разработка

Этот репозиторий содержит исходники продукта. Готовые ZIP и wheel публикуются в Releases и не хранятся в текущем дереве Git.

- [Окружение, устройство проекта и тесты](docs/DEVELOPMENT.md)
- [Сборка и выпуск версии](docs/RELEASING.md)
- [Контракт продукта](docs/agent-archive/IMPLEMENTATION.md)

Исходный desktop-проект [Video-Transcribe](https://github.com/SillWo/Video-Transcribe) сохраняется отдельно; дальнейшая разработка агентного продукта ведётся здесь.
