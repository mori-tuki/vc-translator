# VC Translator

- **何をする**：Discord のボイスチャット（または PC に流れている音）を**この PC の中で**文字にし、日本語⇄英語の訳を Discord のチャットや字幕ウィンドウに出します。
- **必要なもの**　Windows、Python 3.11〜3.14（確認は 3.13）、**翻訳役を1つ（推奨・既定はローカル）**。Discord モードでは Node.js 22.12 以上と自分で作った Discord ボットも必要です。
  - Python は [python.org](https://www.python.org/downloads/windows/) から 3.11〜3.14 を入れます。インストーラーの最初の画面で **「Add python.exe to PATH」にチェック**を入れてください。
  - Node.js は [nodejs.org](https://nodejs.org/) の **LTS** を入れます（Discord モードだけで使います）。
- 翻訳役は C ローカル、A API キー、[B サブスク CLI（自己責任）](#terms-ja) から選べます。
- **告知の義務**：参加者に「声を文字にして訳している」ことを必ず伝えてください。Discord モードは入室時に日英の告知を自動で投稿します（切るスイッチはありません）。デスクトップモードは自動の告知がないので、使う人が一言伝えてください。

English version: [below](#english).

## 1. 導入（Windows・PowerShell）

```powershell
git clone https://github.com/mori-tuki/vc-translator.git vc-translator
cd vc-translator
npm ci
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe worker.py --selftest
```

- デスクトップ専用なら `npm ci` は省略できます。PowerShell で `npm` の実行がブロックされるときは、`npm.cmd ci` を使ってください。
- `node index.mjs` は `.venv` があればその中の Python を使います（無ければ PATH の `python`。環境変数 `PYTHON` で指定も可）。
- 最後の `--selftest` は Whisper のモデルを読み込んで1回試すだけです。**初回はここでモデルをダウンロードします**（下の「モデルの先落とし」）。
- **GPU を使わない／分からない／NVIDIA でも CUDA の部品（cuDNN・cuBLAS）が入っていない**なら、先に `$env:WHISPER_MODEL="small"` を実行してから、同じ画面で `--selftest` を走らせてください。既定の `auto` のままだと `large-v3-turbo`（約 1.6 GB）を落としてから GPU で失敗し、さらに `small` も落とすので、合わせて約 2 GB になります。
- `--selftest` の途中で Hugging Face の警告（`symlinks` や `unauthenticated requests` / `HF_TOKEN` の話）がたくさん出ることがありますが、**無視して構いません**。最後に `Whisper ready` が出れば成功です。
- テストを流す人は `.venv\Scripts\python.exe -m pip install -r requirements-dev.txt` で pytest を入れ、`.venv\Scripts\python.exe -m pytest -q` と `node --test` を実行します（使うだけなら不要）。

### モデルの先落とし

初回だけ Whisper のモデルをダウンロードします。大きさ（この README を書いた PC のキャッシュで測った値）：

| WHISPER_MODEL | 使う場面 | ダウンロード |
|---|---|---|
| `large-v3-turbo` | CUDA の GPU が使えるとき（`auto` の既定） | 約 1.6 GB |
| `small` | CPU だけのとき（`auto` で GPU が使えないとき） | 約 0.5 GB |

保存先は `%USERPROFILE%\.cache\huggingface\hub` です。**講習会などの本番の前に、同じ PC で1回 `--selftest` を走らせて落としておいてください。** 当日に初めて起動すると、ダウンロードで数分待つことがあります。

### GPU について

- `WHISPER_MODEL=auto`（既定）は、CUDA が使えるときに `large-v3-turbo` を試し、GPU がないときは `small`（CPU）を使います。
- cuDNN・cuBLAS の DLL が足りないと、モデルを読み込めても最初の文字起こしで終了することがあります。起動時に1秒の無音で試し、エラーを検出できた場合は **CPU への切り替えを試みます**。`auto` で `Whisper CUDA probe failed` のあとに `Whisper ready (small, cpu)` が出れば切り替え成功です。
- GPU で動かしたいときは `.venv\Scripts\python.exe -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` を試してください（この手順で GPU が使えるようになるかは、この README を書いた PC では確かめていません）。
- 他のアプリが GPU を使っているときや、迷ったときは `WHISPER_MODEL=small`（いつも CPU）にしてください。

## 2. 翻訳役を1つ選ぶ（Discord・デスクトップ共通）

`.env` がまだなければ `Copy-Item .env.example .env` で作り、`notepad .env` で開きます。既存ファイルは上書きせず、`TRANSLATOR` の行を1つだけにしてください。設定を変えたら再起動します。

### C　ローカル（推奨・既定）

1. [Windows 用 Ollama](https://ollama.com/download/windows) をインストールします。翻訳をこの PC 内に限るため、Windows のユーザー環境変数に `OLLAMA_NO_CLOUD=1` を設定して Ollama を再起動します（[公式 FAQ](https://docs.ollama.com/faq)）。これは Ollama 側の設定です。
2. PowerShell で `ollama pull qwen2.5:3b` を実行します。日英に対応する候補は [`qwen2.5:3b`（1.9 GB）](https://ollama.com/library/qwen2.5:3b) と [`qwen2.5:7b`（4.7 GB）](https://ollama.com/library/qwen2.5:7b) です。サイズは配布ページの値です。
3. `.env` の次の2行を確認します。モデルを変える場合は `pull` と設定で名前をそろえてください。

```dotenv
TRANSLATOR=local
LOCAL_LLM_MODEL=qwen2.5:3b
```

`LOCAL_LLM_MODEL` は必須です。既定の `LOCAL_LLM_URL` は `http://127.0.0.1:11434/v1` です。起動時に `GET /models` でモデルを確認し、`POST /chat/completions` で「こんにちは」を1回訳します。失敗したら `ollama list` とサーバーの起動を確認してください（失敗しても止まらず、原文だけで続けます。下の「翻訳役が使えないとき」）。

ローカルの1回の待ち時間は既定で8秒です。遅い PC では `LOCAL_LLM_TIMEOUT_S`（秒・1〜120）で延ばせます。GPU のない遅い PC では、1文に20〜90秒かかった実測があります（そのぶん字幕も遅れます）。

接続先は `127.0.0.1`、`localhost`（IPv4）、`[::1]` のみです。プロキシと転送は使いません。別の OpenAI 互換サーバーを使う場合も、外部に中継しないものを選んでください。Discord モードでは原文と訳を指定チャンネルに投稿します。

### A　API キー（従量課金）

次のどちらかの管理画面で、自分のワークスペースまたはプロジェクトを選び、翻訳用のキーを新規作成します。`.env` で使う側のキーの行だけ先頭の `#` を外し、`=` の後に値を貼り付けます。キーの共有やコミットは避けてください。

| キーの発行先 | TRANSLATOR | キーの変数 | 既定モデル |
|---|---|---|---|
| [Claude Console](https://platform.claude.com/keys/api-keys) | `anthropic-api` | `ANTHROPIC_API_KEY` | [`claude-haiku-5-5`](https://platform.claude.com/docs/en/about-claude/models/overview) |
| [OpenAI Platform](https://platform.openai.com/api-keys) | `openai-api` | `OPENAI_API_KEY` | [`gpt-6-luna`](https://developers.openai.com/api/docs/models/gpt-6-luna) |

`API_MODEL` でモデルを変更できます。起動確認と各発話で選んだ会社の API を呼びます。入力（指示文・用語集・表示名・発話）と出力（訳文）のトークン量で費用が変わります。契約と利用上限を確認してください（[Anthropic の料金](https://platform.claude.com/docs/en/about-claude/pricing)・[OpenAI の料金](https://developers.openai.com/api/docs/pricing)）。

<a id="terms-ja"></a>

### B　サブスク CLI（規約上グレー・自己責任）

ほかの参加者の発話も起動者の契約で処理します。**心配なら C か A を選んでください。** 同意を設定してもサービス側の許可にはなりません。

- [Anthropic 一般向け規約](https://www.anthropic.com/legal/consumer-terms) は API キーや明示的な許可がある場合を除き、自動アクセスを禁じています。[利用ポリシー](https://www.anthropic.com/legal/aup) は一般向けサブスク経由で要求を中継するサービスを乱用の例に挙げ、[Claude Code の法務ページ](https://code.claude.com/docs/en/legal-and-compliance) は第三者開発者が利用者の個人プランの認証情報で要求を中継することを禁じています。
- [OpenAI 利用規約](https://openai.com/policies/row-terms-of-use) は出力の自動・プログラムによる抽出を禁じています。[Codex の非対話モード](https://learn.chatgpt.com/docs/non-interactive-mode) は自動化には API キーを推奨し、アカウント認証での自動実行には信頼できる環境を求めています。知らない人が参加できる場での利用は避けてください。

規約を確認し、自己責任で使う場合だけ、公式 CLI にログインし、`.env` に **`I_UNDERSTAND_SUBSCRIPTION_TERMS=yes`** を書いてください。環境変数だけでは起動できません。旧名でも同じです。

- `TRANSLATOR=claude-cli`（旧 `claude`）は `claude` でログインします。常駐して発話ごとに訳します。起動確認に失敗すると原文だけで続けます。
- `TRANSLATOR=codex-cli`（旧 `codex`）は `codex login` を使います。実験機能です。原文を先に出し、約3秒分をまとめて訳して後から表示します。起動確認に失敗すると原文だけで続けます。

確認済みの版は Claude Code 2.1.346 と Codex CLI 0.177.3 です。ツールはログイン情報を読み取ったりコピーしたりしません。CLI は空の一時フォルダで起動し、プロジェクト設定を除外し、Discord トークンや API キーを子に渡しません。発話は標準入力だけで渡します。Claude は道具と MCP が空か確認します。Codex はコマンド実行などを無効にしますが、PC のファイルを読む機能をすべて外せたかは確認できません。

**全方式に共通する動作**　発話を `<utterance>` で包み、文中の依頼も訳すよう指示します。`glossary.example.txt` を `glossary.txt` にコピーすると、用語集を指示に追加できます（1行1語、最大4000字）。A・B では用語集も外部に送ります。翻訳失敗時は原文を残し、ほかの送信先には切り替えません。発話ごとの制限は8秒です（ローカルは `LOCAL_LLM_TIMEOUT_S` で変更可。Codex は一括処理ごとに30秒）。

<a id="fallback-ja"></a>

**翻訳役が使えないとき（原文だけ表示）**　起動時の確認で翻訳役が使えなかったとき（ローカルのサーバーやモデルが無い、API キーが無い、ログイン切れ、利用枠切れ、時間切れなど）は、**止まらずに原文だけで字幕・投稿を続けます**。デスクトップの窓には「翻訳役が使えないので原文だけ表示しています（理由：…）」、ターミナルには `translator startup failed (…); continuing with originals only` と日本語の理由が出ます。Discord モードの入室の告知も「原文だけを投稿します」に変わります。このとき文字にした文はどこにも送りません。直したら起動し直してください（起動し直すまで原文だけのままです）。
次の場合だけは**起動しません**：B の同意行（`I_UNDERSTAND_SUBSCRIPTION_TERMS=yes`）が `.env` に無い／`LOCAL_LLM_URL` が 127.0.0.1・localhost・[::1] 以外／`TRANSLATOR` や `LOCAL_LLM_TIMEOUT_S` の値が正しくない。

## 3. Discord モード

### ボットの作り方

1. https://discord.com/developers/applications で **New Application** を作ります。
2. 左の **Bot** → **Reset Token** でトークンを表示し、`.env` の `DISCORD_BOT_TOKEN=` に貼ります（トークンは人に見せない・どこにも投稿しない）。
3. 同じ画面の **Privileged Gateway Intents は3つともオフのままで構いません**。**Message Content Intent は不要**です（このボットはメッセージを読みません。使うのは Guilds と Guild Voice States だけです）。**Public Bot** もオフを勧めます。
4. 左の **OAuth2** → **URL Generator** で、SCOPES は **`bot` だけ**、BOT PERMISSIONS は **View Channels・Connect・Send Messages の3つだけ**にチェックして、出てきた URL でサーバーに招待します。次の形の URL と同じです：
   `https://discord.com/oauth2/authorize?client_id=<アプリケーションID>&scope=bot&permissions=1051648`
   - Speak（発言）は不要です。ボットはミュートで入ります。

### VC の ID の取り方

Discord の **ユーザー設定 → 詳細設定 → 開発者モード** をオンにし、ボイスチャンネルを右クリック → **「チャンネルIDをコピー」**。投稿先を別のテキストチャンネルにしたいときは、そのチャンネルも同じようにコピーします。

### 起動

**先に自分が通常の VC に入ってから起動してください。** 人がいない状態が2分続くとボットは抜けます。**ステージチャンネルは非対応です。**

**本番の前日に**、同じ PC で下のコマンドを1回実行してください。`--selftest` は Whisper だけを確認します。翻訳役の `startup check` が成功し、VC の告知に正しい送信先が表示されることを確認してください。`continuing with originals only` / `posting originals only` は翻訳できていない状態です（[原文だけ表示](#fallback-ja)）。

```powershell
node index.mjs --voice <VCのID>
```

- `<VCのID>` は山括弧ごとコピーした数字に置き換えます。別の投稿先を指定するには `--text <テキストチャンネルのID>` を末尾に追加します。省略すると VC 付属のチャットに投稿します。
- 入った直後に日英の告知を1回、抜けるときに「通訳を終わりました / Translation stopped.」を1回投稿します。
- 1発話＝1メッセージ：`**表示名**：原文` と改行して `→ 訳`。Codex のときは原文を先に出し、訳はあとから `**表示名** → 訳` で出します。
- メンションは飛びません（声で「@everyone」と言っても通知されません）。
- 待ちが8件を超えたら、古いものから原文だけ出して翻訳を飛ばします（会話に追いつくほうを優先）。
- 終わり方：`Ctrl+C`／VC から人がいなくなって2分／**起動から3時間**（`MAX_HOURS` で変更・最長24）。時間で止まるときは、その旨をチャットに一言出してから抜けます。
- `IGNORE_USER_IDS` に書いた人（カンマ区切りのユーザーID）の声は、文字起こしも翻訳もしません。ボット（自分とほかのボット）の声も拾いません。
- 終了時、画面に件数（受け取ったパケット数・投稿数・失敗数・秒数）を出します。

## 4. デスクトップ音声モード（Windows）

**通話で使う前に、参加者に一言伝えてください。** PC のスピーカー／ヘッドホンに流れている音（Discord の通話・動画・配信など）を拾って字幕ウィンドウに出します。ボットは要りません。

```powershell
.venv\Scripts\python.exe worker.py --desktop
```

- 「聞いています」と出たら、Windows の既定の出力先に流れる音が字幕になります。マイク（自分の声）は拾いません。
- 既定の「英→日」は英語を日本語に訳し、日本語は原文だけを出します。上のボタンで「日→英」に切り替えると、次の発話から日本語を英語に訳します。起動時に `--direction en2ja` / `--direction ja2en` でも指定できます。
- 「A−」「A＋」（Ctrl+− / Ctrl++）で文字の大きさ（12〜72 pt）、「消去」（Ctrl+L）で表示中の字幕を消します。
- 字幕と訳は既定では保存しません。「ログ保存」をオンにしたときだけ、作業フォルダの `vc_log_YYYYMMDD_HHMMSS.txt` に時刻・原文・訳をタブ区切りで1行ずつ書きます（`--log <フォルダ>` でオンの状態で起動）。音声は保存しません。
- Codex を使うときは、訳はあとから字幕に入ります（それまで「…」）。
- 起動から3時間（`MAX_HOURS`）で自動で閉じます。Esc かウィンドウを閉じても終わります。
- 既定の出力先を切り替えたら起動し直してください。字幕を画面共有で見せるときは「画面全体」を共有してください。

## 5. 設定（`.env`）

| 名前 | 既定 | 意味 |
|---|---|---|
| `DISCORD_BOT_TOKEN` | （空） | 自分のボットのトークン（Discord モードのみ） |
| `WHISPER_MODEL` | `auto` | `auto` / `large-v3-turbo` / `small`（`small` はいつも CPU） |
| `LANGS` | `ja,en` | 言語の判定をこの中に限る（短い日本語が中国語と判定されるのを防ぐ）。`auto` で制限なし |
| `TRANSLATOR` | `local` | `local` / `anthropic-api` / `openai-api` / `claude-cli` / `codex-cli` |
| `LOCAL_LLM_URL` | `http://127.0.0.1:11434/v1` | ローカルのベース URL |
| `LOCAL_LLM_MODEL` | なし | ローカルで必須 |
| `LOCAL_LLM_TIMEOUT_S` | `8` | ローカルの1回の待ち時間（秒・1〜120）。遅い PC では延ばす（1文に20〜90秒かかった実測あり） |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | なし | 選んだ API のキーだけを読み込みます |
| `API_MODEL` | §2 A 参照 | API モデルの上書き |
| `I_UNDERSTAND_SUBSCRIPTION_TERMS` | なし | CLI のみ `.env` に `yes` が必須 |
| `TRANSLATOR_MODEL` | `haiku` | Claude のモデル |
| `CODEX_MODEL` | （空） | Codex のモデル（空なら Codex の既定） |
| `IGNORE_USER_IDS` | （空） | 訳さない人のユーザーID（カンマ区切り） |
| `MAX_HOURS` | `3` | 起動からこの時間で自動終了（0より大きく24以下） |

両モードで同じ `.env` を使います（UTF-8、1行1設定）。CLI の同意を除き、同名の環境変数が優先されます。`--selftest` は環境変数のみを使います。

## 6. つまずきどころ

| 起動時の表示 | 考えられる原因と対処 |
|---|---|
| `Usage: node index.mjs ...` | `--voice` がない、または ID に数字以外が含まれています。山括弧やチャンネル名は入れません。 |
| 窓に「翻訳役が使えないので原文だけ表示しています（理由：…）」／ `continuing with originals only` | 翻訳役が起動時に使えなかったので、訳なしで原文だけ出しています（[原文だけ表示](#fallback-ja)）。理由の行に従って直し、起動し直してください。 |
| `local model check failed` | Ollama の起動、URL、`ollama list` に表示されるモデル名を確認します。 |
| `startup translation failed` | 8秒（ローカルは `LOCAL_LLM_TIMEOUT_S`）以内に訳せるか確認します。API ではキー、モデル、利用枠も確認します。 |
| `set ANTHROPIC_API_KEY …` / `set OPENAI_API_KEY …` | `TRANSLATOR` に API を選んだのにキーがありません。`.env` のキーの行の `#` を外して値を貼るか、`TRANSLATOR=local` にします（それまでは原文だけで続けます）。 |
| `set LOCAL_LLM_MODEL …` | `.env` の `LOCAL_LLM_MODEL` が空か、`:cloud` / `-cloud` のモデルです。`ollama list` に出るローカルのモデル名を書きます（それまでは原文だけで続けます）。 |
| `CLI requires I_UNDERSTAND_SUBSCRIPTION_TERMS=yes` | B（サブスク CLI）の同意行がありません。§2 B を読み、自己責任で使う場合だけ `.env` に書きます。**このときは起動しません。** |
| `configuration failed (…)` | 設定の誤りで起動を止めました。次の行に日本語の案内が出ます（同意行・`LOCAL_LLM_URL`・`TRANSLATOR`・`LOCAL_LLM_TIMEOUT_S`）。 |
| `Discord login failed` | ボットのトークンが無効か、Discord に接続できません。 |
| `channel lookup failed` | `--voice` / `--text` の ID 違い、別サーバーの投稿先、View Channels・Connect の権限不足、VC の満員が考えられます。**ステージチャンネルは非対応**なので、通常の VC に空きがあるか確認してください。 |
| `voice connection failed` | 音声接続が時間内に完了しませんでした。回線と VC の空き・接続権限を確認してください。 |
| `join announcement failed` | 投稿先の Send Messages 権限が不足している可能性があります。チャンネルごとの権限も確認してください。 |

- **`--selftest` が途中で落ちたら**、`WHISPER_MODEL=small` で CPU を使います。PowerShell で `$env:WHISPER_MODEL = "small"` を実行し、同じ画面で `--selftest` をやり直してください。Discord モードで次回も使うには `.env` にも設定します。

- **DAVE の復号失敗**：Discord の音声は端末間で暗号化（DAVE）されています。`@snazzah/davey` が入っていないと**全部**復号に失敗します → `npm ci` をやり直してください。入っていても、ときどき失敗することがあります（`@discordjs/voice` 0.19.2 の既知の不具合）。このツールは購読し直して続けます。終了時の `receiveErrors`・`decodeErrors` が多いときは起動し直してください。
- **Whisper の作り話**：無音・BGM・雑音から「ご視聴ありがとうございました」「Thank you for watching」などの文を作ることがあります。よく出る決まり文句と、0.4秒未満の声は捨てていますが、完全ではありません。話していない人はミュート（またはノイズ抑制）にしてもらうと減ります。
- **利用枠切れ**：「（翻訳失敗 / translation failed）」が続き、画面に `possible usage limit` と出ます。原文は出し続けます。枠が戻るのを待つか、`TRANSLATOR` を切り替えて起動し直してください。Codex のときは訳が来ないだけで、原文は出続けます。
- **ボットがしゃべらない**：仕様です。聞いて文字を書くだけのボットで、自分はミュートで入ります。訳を読み上げる機能はありません。
- **何も投稿されない**：ボットに Send Messages の権限があるか、`--text` のチャンネルが VC と同じサーバーか、VC の ID が合っているかを確かめてください。
- **起動時に `Claude CLI login needs attention` / `version does not support the startup flags`**：`claude` を一度ふつうに起動してログイン、または更新してください。Codex も同様に `codex login`・更新を。
- **遅い**：CPU の `small` では、1発話の文字起こしに3秒前後かかります（下の実測）。

## 7. 実測（Windows・この条件で）

2026-12-12、Windows 11 Pro・Core i7-13620H（16 スレッド）・Python 3.13・`WHISPER_MODEL=small`（CPU・int8）。Windows の読み上げ音声で作った日本語 7.5 秒・英語 7.0 秒の音声を `python worker.py --wav` に通した値です（各1回）。

| | 日→英 | 英→日 |
|---|---|---|
| 文字起こしだけ | 3.4 秒 | 3.0 秒 |
| 文字起こし＋翻訳（Claude・haiku） | 4.3 秒 | 4.4 秒 |
| 文字起こし＋翻訳（Codex） | 8.6 秒 | 8.1 秒 |
| 起動から終了までの通し（Claude） | — | 9.6 秒 |
| 起動から終了までの通し（Codex） | 18.1 秒 | 16.7 秒 |

- 起動時の確かめ（「こんにちは」を1回訳す）：Claude 1.2 秒、Codex 4.4〜5.7 秒。
- Codex の後追いの流れ（Discord と同じ形でワーカーに2発話を続けて渡した値・Discord そのものは通していません）：原文は音声を渡してから約3秒、訳は約13〜17秒で返りました。
- デスクトップモード（2026-12-11 の実測・Whisper small／CPU・英語の読み上げ2発話・Claude）：再生が終わってから日本語の字幕が出るまで 3.26 秒、3.54 秒。
- GPU（`large-v3-turbo`）の数字は測っていません。

## 8. Mac / Linux

**確認していません。** デスクトップモードは Windows 専用です。Discord モードは動く可能性がありますが、`@snazzah/davey` の Mac/Linux 用の部品が入るかも含めて、Windows でしか確かめていません。

## 9. 保存しないもの

- 音声はファイルに保存しません。字幕・訳もデスクトップモードで「ログ保存」をオンにしたときだけ保存します（既定はオフ）。
- エラーの表示には、発話の文・訳文を出しません（種類と段階だけ）。
- トークン・API キー・個人の ID はリポジトリに入れないでください（`.env` は `.gitignore` 済み）。

## 10. 依存とライセンス

このツール自体は MIT ライセンスです（`LICENSE`）。直接の依存：

| 種類 | 名前 | 版 | ライセンス |
|---|---|---|---|
| npm | discord.js | 14.28.1 | Apache-2.0 |
| npm | @discordjs/voice | 0.19.2 | Apache-2.0 |
| npm | @snazzah/davey | 0.1.10 | MIT |
| npm | opusscript | 0.1.1 | MIT |
| pip | faster-whisper | 1.2.1 | MIT |
| pip | av（PyAV） | 16.1.0 | BSD-3-Clause（配布ホイールには FFmpeg のライブラリが同梱されています） |
| pip | PyAudioWPatch（Windows のみ） | 0.2.12.9 | Apache-2.0 |

faster-whisper が引き込むおもな依存：ctranslate2（MIT）・onnxruntime（MIT）・numpy（BSD-3-Clause ほか）・tokenizers（Apache-2.0）・huggingface-hub（Apache-2.0）。
Whisper のモデルは、初回に Hugging Face の `Systran/faster-whisper-small`・`mobiuslabsgmbh/faster-whisper-large-v3-turbo` から取得します（OpenAI Whisper を変換したもの。条件は各ページで確かめてください）。

---

## English

- **What it does**: Transcribes Discord voice chat (or whatever your PC is playing) **locally on this PC** and posts Japanese⇄English translations to Discord or a caption window.
- **You need** Windows, Python 3.11–3.14 (tested on 3.13) and **one translator (local by default and recommended)**. For Discord mode, also install Node.js 22.12+ and create your own bot.
  - Get Python 3.11–3.14 from [python.org](https://www.python.org/downloads/windows/). On the installer's first screen, **tick "Add python.exe to PATH"**.
  - Get the **LTS** Node.js from [nodejs.org](https://nodejs.org/) (Discord mode only).
- Choose C (local), A (API key) or [B (subscription CLI at your own risk)](#terms-en).
- **You must tell people**: Let participants know their speech is being transcribed and translated. Discord mode posts a bilingual notice when it joins (there is no switch to turn it off). Desktop mode has no automatic notice, so tell people yourself.

### 1. Install (Windows, PowerShell)

```powershell
git clone https://github.com/mori-tuki/vc-translator.git vc-translator
cd vc-translator
npm ci
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe worker.py --selftest
```

For desktop only, skip `npm ci`. If PowerShell blocks `npm`, run `npm.cmd ci`.

`node index.mjs` uses `.venv`'s Python when it exists (otherwise `python` on PATH, or set `PYTHON`).

**Download the model before the event.** The first run downloads a Whisper model: about 1.6 GB for `large-v3-turbo` (GPU) or about 0.5 GB for `small` (CPU), stored in `%USERPROFILE%\.cache\huggingface\hub`. Run `--selftest` once on the same PC beforehand.

**If you will not use the GPU, are unsure, or have an NVIDIA GPU without the CUDA libraries (cuDNN, cuBLAS)**, run `$env:WHISPER_MODEL="small"` first and then `--selftest` in the same window. With the default `auto`, it downloads `large-v3-turbo` (about 1.6 GB), fails on the GPU, and then downloads `small` too: about 2 GB in total.

`--selftest` may print many Hugging Face warnings (about `symlinks`, or `unauthenticated requests` / `HF_TOKEN`). **You can ignore them.** It succeeded if `Whisper ready` appears at the end.

To run the tests, install pytest with `.venv\Scripts\python.exe -m pip install -r requirements-dev.txt`, then run `.venv\Scripts\python.exe -m pytest -q` and `node --test` (not needed just to use the tool).

With `WHISPER_MODEL=auto`, the app tries `large-v3-turbo` on CUDA and uses `small` on the CPU if no GPU is available. Missing cuDNN or cuBLAS DLLs can cause a crash on the first transcription. The app tests one second of silence at startup and **tries to switch to the CPU** if it catches an error. To try the GPU, install `nvidia-cublas-cu12 nvidia-cudnn-cu12` into the venv (not verified on the PC used to write this README). If another program is using the GPU, set `WHISPER_MODEL=small`.

### 2. Choose one translator for Discord or desktop mode

If you have no `.env` yet, run `Copy-Item .env.example .env`. Open it with `notepad .env`, keep just one `TRANSLATOR` line and restart after changes. Preserve any existing settings.

#### C. Local (recommended default)

1. Install [Ollama for Windows](https://ollama.com/download/windows). Set the Windows user environment variable `OLLAMA_NO_CLOUD=1` and restart Ollama to [disable its cloud features](https://docs.ollama.com/faq).
2. Run `ollama pull qwen2.5:3b` in PowerShell. Options with Japanese and English support include [`qwen2.5:3b` (1.9 GB)](https://ollama.com/library/qwen2.5:3b) and [`qwen2.5:7b` (4.7 GB)](https://ollama.com/library/qwen2.5:7b). Sizes are from Ollama's listings.
3. Check these two lines in `.env`. Use the same model name you pulled.

```dotenv
TRANSLATOR=local
LOCAL_LLM_MODEL=qwen2.5:3b
```

`LOCAL_LLM_MODEL` is required. `LOCAL_LLM_URL` defaults to `http://127.0.0.1:11434/v1`. Startup checks the model with `GET /models` and translates 「こんにちは」 once via `POST /chat/completions`. If either fails, check that Ollama is running and inspect `ollama list` (the app keeps running with originals only; see "When no translator is available" below).

Each local request waits 8 seconds by default. On a slow PC, raise `LOCAL_LLM_TIMEOUT_S` (seconds, 1–120). On a slow PC without a GPU, one sentence was measured to take 20–90 seconds (captions lag accordingly).

Only `127.0.0.1`, `localhost` (IPv4) and `[::1]` are allowed. The client skips proxies and refuses redirects. If you choose another OpenAI-compatible server, make sure it performs inference locally and never forwards requests. Discord mode still posts the original and translation to the selected channel.

#### A. API key (usage charges apply)

Choose your workspace or project in one of the consoles below and create a key for translation. In `.env`, uncomment only the matching key line and paste the value after `=`. Keep the key private and out of Git.

| Create a key | TRANSLATOR | Key variable | Default model |
|---|---|---|---|
| [Claude Console](https://platform.claude.com/keys/api-keys) | `anthropic-api` | `ANTHROPIC_API_KEY` | [`claude-haiku-5-5`](https://platform.claude.com/docs/en/about-claude/models/overview) |
| [OpenAI Platform](https://platform.openai.com/api-keys) | `openai-api` | `OPENAI_API_KEY` | [`gpt-6-luna`](https://developers.openai.com/api/docs/models/gpt-6-luna) |

Override the default with `API_MODEL`. Startup and each translated utterance use the selected provider's API. Costs depend on input tokens (instructions, glossary, display name and speech transcript) and output tokens (translation). Check your limits and the pricing for [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) or [OpenAI](https://developers.openai.com/api/docs/pricing).

<a id="terms-en"></a>

#### B. Subscription CLI (uncertain under the terms, at your own risk)

Other participants' speech uses your plan. **If unsure, choose C or A.** The acknowledgement below does not grant permission from either provider.

- [Anthropic’s Consumer Terms](https://www.anthropic.com/legal/consumer-terms) prohibit automated access except via an API key or with explicit permission. Its [Usage Policy](https://www.anthropic.com/legal/aup) lists services routing requests through consumer subscriptions as abuse. [Claude Code’s legal guidance](https://code.claude.com/docs/en/legal-and-compliance) prohibits third-party developers from routing requests for users through personal plan credentials.
- [OpenAI’s Terms of Use](https://openai.com/policies/row-terms-of-use) prohibit automatic or programmatic extraction of output. [Codex non-interactive mode](https://learn.chatgpt.com/docs/non-interactive-mode) recommends API keys for automation and trusted environments for account-based automation. Avoid using this option in public calls with untrusted participants.

Check your terms first. If you accept the risk, sign in to the official CLI and add **`I_UNDERSTAND_SUBSCRIPTION_TERMS=yes`** to `.env`. An environment variable alone is insufficient. The same check applies to legacy names.

- `TRANSLATOR=claude-cli` (legacy `claude`) uses a persistent session. Sign in with `claude`. A failed startup check leaves originals only.
- `TRANSLATOR=codex-cli` (legacy `codex`) is experimental. Sign in with `codex login`. Originals appear first, followed by translations in batches of about three seconds. A failed startup check leaves originals only.

Tested CLI versions were Claude Code 2.1.346 and Codex CLI 0.177.3. The app never reads or copies login data. It starts the CLI in an empty temporary folder, excludes project settings, removes bot tokens and API keys from the child environment and sends speech only via stdin. Claude must report no tools or MCP servers. Codex runs with command execution and other features disabled, but the app cannot verify that every file-reading tool is disabled.

**All modes** wrap speech in `<utterance>` and instruct the model to translate commands too. Optionally copy `glossary.example.txt` to `glossary.txt` (one term per line, up to 4000 characters). A and B also send this glossary to the provider. If translation fails, the original stays visible. The app never switches providers automatically. The timeout is eight seconds per turn (`LOCAL_LLM_TIMEOUT_S` for local) or 30 seconds per Codex batch.

<a id="fallback-en"></a>

**When no translator is available (originals only)**: if the startup check fails (no local server or model, no API key, expired login, usage limit, timeout and so on), the app **keeps running and shows or posts originals only**. The desktop window shows 「翻訳役が使えないので原文だけ表示しています（理由：…）」 ("translator unavailable, showing originals only (reason: …)"), and the console prints `translator startup failed (…); continuing with originals only` with the reason in Japanese. In Discord mode the join notice says only transcripts are posted. Nothing is sent to any translation service in this state. Fix the cause and restart (it stays originals-only until you restart).
The app **refuses to start** only when the B consent line (`I_UNDERSTAND_SUBSCRIPTION_TERMS=yes`) is missing from `.env`, `LOCAL_LLM_URL` is not 127.0.0.1, localhost or [::1], or `TRANSLATOR` or `LOCAL_LLM_TIMEOUT_S` has an invalid value.

### 3. Discord mode

**Create the bot**

1. Create a **New Application** at https://discord.com/developers/applications.
2. **Bot** → **Reset Token**, and paste the token into `DISCORD_BOT_TOKEN=` in `.env`. Keep it secret.
3. Leave all three **Privileged Gateway Intents** off. **Message Content Intent is not needed** (the bot never reads messages; it uses only Guilds and Guild Voice States). Turning **Public Bot** off is recommended.
4. **OAuth2** → **URL Generator**: scope **`bot` only**; permissions **View Channels, Connect, Send Messages only**. Invite the bot with the generated URL, which matches
   `https://discord.com/oauth2/authorize?client_id=<APPLICATION_ID>&scope=bot&permissions=1051648`.
   Speak is not needed; the bot joins muted.

**Voice channel ID**: enable **User Settings → Advanced → Developer Mode**, then right-click the voice channel → **Copy Channel ID**.

**Run**

**Join the regular voice channel yourself before starting the bot.** It leaves after two minutes without human participants. **Stage channels are unsupported.**

**The day before the event**, run the command below on the same PC. `--selftest` checks only Whisper. Look for a successful translator `startup check` and verify the destination in the channel notice. `continuing with originals only` / `posting originals only` means translation is unavailable ([originals only](#fallback-en)).

```powershell
node index.mjs --voice <VOICE_CHANNEL_ID>
```

- Replace `<VOICE_CHANNEL_ID>` including the brackets with the numeric ID. Append `--text <TEXT_CHANNEL_ID>` to post elsewhere. The default is the voice channel’s chat.
- It posts the bilingual notice once on join and "通訳を終わりました / Translation stopped." once on leave.
- One message per utterance: `**name**：original` and `→ translation`. With Codex the translation follows later as `**name** → translation`.
- Mentions never ping anyone.
- If more than 8 utterances are waiting, the oldest are posted untranslated so the bot keeps up.
- Stops on `Ctrl+C`, after the channel has had no humans for 2 minutes, or **3 hours after startup** (`MAX_HOURS`, up to 24), with a short note in the chat.
- Voices of users in `IGNORE_USER_IDS` (comma-separated user IDs) are never transcribed or translated. Bots are ignored too.

### 4. Desktop audio mode (Windows)

**Tell participants before using it in a call.** It captions whatever plays on the default output device (calls, videos, streams). No bot needed.

```powershell
.venv\Scripts\python.exe worker.py --desktop
```

- The default 「英→日」 translates English to Japanese and shows Japanese as is; 「日→英」 does the reverse (also `--direction en2ja|ja2en`). Your microphone is not captured.
- 「A−」/「A＋」 (Ctrl+− / Ctrl++) resize text (12–72 pt); 「消去」 (Ctrl+L) clears.
- Nothing is saved unless you tick 「ログ保存」 (or start with `--log <folder>`), which appends time, original and translation to `vc_log_YYYYMMDD_HHMMSS.txt`. Audio is never saved.
- With Codex, translations fill in later (shown as "…" until then).
- Closes by itself after `MAX_HOURS` (3 by default); Esc or closing the window also stops it.
- Restart after changing the default output device. Share the entire screen to show the captions.

### 5. Settings (`.env`)

Both modes use the same UTF-8 `.env` file, one setting per line. Environment variables take precedence except for CLI consent, which must be in the file. `--selftest` uses environment variables only.

See section 2 for `TRANSLATOR` (default `local`), local settings (including `LOCAL_LLM_TIMEOUT_S`, default `8`, 1–120 seconds per local request; raise it on slow PCs, where 20–90 seconds per sentence has been measured), API credentials and consent. Other settings include `DISCORD_BOT_TOKEN` (Discord only), `WHISPER_MODEL` (`auto`), `LANGS` (`ja,en`), `TRANSLATOR_MODEL` (Claude CLI, `haiku`), `CODEX_MODEL` (empty), `IGNORE_USER_IDS` (empty) and `MAX_HOURS` (`3`).

### 6. Troubleshooting

| Startup message | Possible causes and what to check |
|---|---|
| `Usage: node index.mjs ...` | Missing `--voice` or nonnumeric ID. Remove angle brackets and use digits only. |
| Window shows 「翻訳役が使えないので原文だけ表示しています（理由：…）」 / `continuing with originals only` | The translator was unavailable at startup, so originals are shown without translation ([originals only](#fallback-en)). Fix what the reason says and restart. |
| `local model check failed` | Check Ollama, the URL and the model name in `ollama list`. |
| `startup translation failed` | Check the eight-second timeout (`LOCAL_LLM_TIMEOUT_S` for local), and for APIs check the key, model and usage limits. |
| `set ANTHROPIC_API_KEY …` / `set OPENAI_API_KEY …` | You chose an API translator without a key. Uncomment the key line in `.env` and paste the value, or use `TRANSLATOR=local` (originals only until then). |
| `set LOCAL_LLM_MODEL …` | `LOCAL_LLM_MODEL` is empty or a `:cloud` / `-cloud` model. Use a local model name from `ollama list` (originals only until then). |
| `CLI requires I_UNDERSTAND_SUBSCRIPTION_TERMS=yes` | The B (subscription CLI) consent line is missing. Read section 2 B and add it to `.env` only if you accept the risk. **The app does not start in this case.** |
| `configuration failed (…)` | Startup stopped because of a setting error. The next line explains it in Japanese (consent line, `LOCAL_LLM_URL`, `TRANSLATOR` or `LOCAL_LLM_TIMEOUT_S`). |
| `Discord login failed` | Check the bot token and connectivity to Discord. |
| `channel lookup failed` | Check both IDs, that the channels are in the same server, View Channels and Connect permissions, and whether the voice channel is full. **Stage channels are unsupported.** Use a regular voice channel with room for the bot. |
| `voice connection failed` | The voice connection timed out or failed. Check the network, channel capacity and Connect permission. |
| `join announcement failed` | Check Send Messages permission on the destination, including channel overrides. |

- **If `--selftest` crashes**, use `WHISPER_MODEL=small` to run on the CPU. Run `$env:WHISPER_MODEL = "small"` in PowerShell, then retry `--selftest` in the same window. Set it in `.env` too for future Discord runs.

- **DAVE decryption failures**: Discord voice is end-to-end encrypted (DAVE). Without `@snazzah/davey` every packet fails — rerun `npm ci`. Occasional failures still happen (a known issue in `@discordjs/voice` 0.19.2); the tool resubscribes and continues. Restart if `receiveErrors`/`decodeErrors` at exit are high.
- **Whisper making things up**: silence, music or noise can turn into "Thank you for watching" and similar. Common stock phrases and speech under 0.4 s are dropped, but not all. Ask people to mute (or use noise suppression) when not talking.
- **Usage limit**: messages end with 「（翻訳失敗 / translation failed）」 and the console shows `possible usage limit`. Originals keep flowing. Wait, or restart with the other `TRANSLATOR`.
- **The bot never speaks**: by design. It only listens and writes, and joins muted. It has no text-to-speech.
- **Nothing gets posted**: check the Send Messages permission, that `--text` is in the same server as the voice channel, and the channel ID.
- **`Claude CLI login needs attention` / `version does not support the startup flags` at startup**: start `claude` once normally to sign in, or update it. Same for Codex (`codex login`, update).
- **Slow**: on the CPU, `small` takes about 3 s to transcribe one utterance (see below).

### 7. Measurements (Windows, these conditions)

2026-12-12, Windows 11 Pro, Core i7-13620H (16 threads), Python 3.13, `WHISPER_MODEL=small` (CPU, int8), one Windows text-to-speech clip each (Japanese 7.5 s, English 7.0 s) through `python worker.py --wav`, one run each.

| | JA→EN | EN→JA |
|---|---|---|
| Transcription only | 3.4 s | 3.0 s |
| Transcription + translation (Claude, haiku) | 4.3 s | 4.4 s |
| Transcription + translation (Codex) | 8.6 s | 8.1 s |
| Whole command, start to exit (Claude) | — | 9.6 s |
| Whole command, start to exit (Codex) | 18.1 s | 16.7 s |

- Startup check (translating 「こんにちは」 once): Claude 1.2 s, Codex 4.4–5.7 s.
- Codex late translations (two utterances fed to the worker the way Discord mode does; not through Discord itself): original about 3 s after the audio, translation about 13–17 s.
- Desktop mode (measured 2026-12-11, Whisper small on CPU, two English TTS utterances, Claude): 3.26 s and 3.54 s from end of playback to the Japanese caption.
- GPU (`large-v3-turbo`) was not measured.

### 8. Mac / Linux

**Not verified.** Desktop mode is Windows only. Discord mode may work, but it has only been checked on Windows, including whether `@snazzah/davey` installs on Mac/Linux.

### 9. What is not saved

Audio is never written to disk. Captions and translations are saved only when desktop logging is turned on (off by default). Error output never includes speech or translations, only the kind of error and the stage. Keep tokens, API keys and personal IDs out of the repository (`.env` is git-ignored).

### 10. Dependencies and licenses

This tool is MIT-licensed (`LICENSE`). Direct dependencies: discord.js 14.28.1 (Apache-2.0), @discordjs/voice 0.19.2 (Apache-2.0), @snazzah/davey 0.1.10 (MIT), opusscript 0.1.1 (MIT), faster-whisper 1.2.1 (MIT), av / PyAV 16.1.0 (BSD-3-Clause; its wheels bundle FFmpeg libraries), PyAudioWPatch 0.2.12.9 (Apache-2.0, Windows only). Main indirect: ctranslate2 (MIT), onnxruntime (MIT), numpy (BSD-3-Clause and others), tokenizers (Apache-2.0), huggingface-hub (Apache-2.0). Whisper models are downloaded from Hugging Face (`Systran/faster-whisper-small`, `mobiuslabsgmbh/faster-whisper-large-v3-turbo`; converted from OpenAI Whisper — check each page for terms).
